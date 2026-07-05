from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element.cutcell import polygon_cut_cell_sample_strains, polygon_cut_cell_stiffness  # noqa: E402
from plate_element.elements import cst_stiffness, cst_strain, q4_stiffness, q4_strain  # noqa: E402
from plate_element.material import PlaneStressMaterial  # noqa: E402
from plate_element.post import von_mises_plane_stress  # noqa: E402
from plate_element.solver import element_dofs, solve_dirichlet  # noqa: E402
from plate_element.sector import (  # noqa: E402
    AnnularSectorGeometry,
    AnnularSectorTrigGeometry,
    annular_sector_stiffness,
    annular_sector_strain,
    annular_sector_trig_stiffness,
    annular_sector_trig_strain,
)
from plate_element.transition import (  # noqa: E402
    transition4_stiffness,
    transition4_strain,
    transition5_stiffness,
    transition5_strain,
    transition6_stiffness,
    transition6_strain,
)

OUT = ROOT / "output" / "reference_strap_plate"


@dataclass(frozen=True)
class Element:
    kind: str
    conn: tuple[int, ...]
    angle: float | None = None
    center: tuple[float, float] | None = None


@dataclass(frozen=True)
class Mesh:
    nodes: np.ndarray
    elements: tuple[Element, ...]
    hole_nodes: dict[str, tuple[int, ...]]
    metadata: dict[str, float | str]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.30)
    rows = []
    stored = {}
    modes = ("all_q4", "as4_t4", "as4_t5", "as6_t6")
    for strip_divisions in (4, 6, 9, 23):
        for mode in modes:
            mesh = build_strap_mesh(mode, strip_divisions=strip_divisions)
            row = solve_strap_case(mesh, material)
            rows.append(row)
            if strip_divisions in (4, 9):
                stored[(mode, strip_divisions)] = (mesh, row["displacement"])
            print({key: value for key, value in row.items() if key != "displacement"})

    reference_rows = []
    for mode in modes:
        mesh = build_strap_mesh(mode, strip_divisions=50)
        row = solve_strap_case(mesh, material)
        reference_rows.append(row)
        print({key: value for key, value in row.items() if key != "displacement"})

    add_reference_errors(rows, reference_rows)
    write_csv(rows, OUT / "reference_strap_node_count_variants_results.csv")
    write_csv(reference_rows, OUT / "reference_strap_internal_reference_N50.csv")
    write_latex(rows, OUT / "reference_strap_node_count_variants_results_table.tex")
    draw_convergence(rows, OUT / "reference_strap_node_count_variants_convergence")
    draw_point_p_errors(rows, OUT / "reference_strap_node_count_variants_point_p_errors")

    q4_mesh, q4_u = stored[("all_q4", 4)]
    as4_mesh, as4_u = stored[("as4_t4", 4)]
    t5_mesh, t5_u = stored[("as4_t5", 4)]
    as6_mesh, as6_u = stored[("as6_t6", 4)]
    draw_meshes(
        (q4_mesh, as4_mesh, t5_mesh, as6_mesh),
        ("all-Q4 chordal", "Q4 + AS4/T4 local patches", "Q4 + AS4/T5 local patches", "Q4 + AS6/T6 local patches"),
        OUT / "reference_strap_node_count_variants_mesh",
    )
    q4_mesh, q4_u = stored[("all_q4", 9)]
    as6_mesh, as6_u = stored[("as6_t6", 9)]
    draw_stresses(
        q4_mesh,
        q4_u,
        as6_mesh,
        as6_u,
        material,
        OUT / "reference_strap_q4_vs_hybrid_stress_N9",
    )


def build_strap_mesh(mode: str, strip_divisions: int) -> Mesh:
    if mode == "hybrid":
        mode = "as6_t6"
    if mode not in {"all_q4", "as4_t4", "as4_t5", "as6_t6", "as6_c5_split", "as6_c5_refined"}:
        raise ValueError("mode must be all_q4, as4_t4, as4_t5, as6_t6, as6_c5_split, or as6_c5_refined")
    if strip_divisions < 1:
        raise ValueError("strip_divisions must be positive")

    arm_half_width = 0.03
    hole_radius = 0.0125
    lower = np.array([0.03, 0.03])
    upper = np.array([0.03, 0.20])
    right = np.array([0.20, 0.03])
    q4_target_h = (0.17 - 0.06) / strip_divisions
    collar_layers = max(1, int(np.ceil(arm_half_width / q4_target_h)))

    nodes: list[tuple[float, float]] = []
    node_map: dict[tuple[float, float], int] = {}
    elements: list[Element] = []
    hole_nodes: dict[str, list[int]] = {}
    vertical_interface_x: list[float] = []
    horizontal_interface_y: list[float] = []

    def add_node(point: np.ndarray | tuple[float, float]) -> int:
        x, y = np.asarray(point, dtype=float)
        key = (round(float(x), 10), round(float(y), 10))
        if key not in node_map:
            node_map[key] = len(nodes)
            nodes.append((float(x), float(y)))
        return node_map[key]

    def square_point(center: np.ndarray, angle: float) -> np.ndarray:
        direction = np.array([np.cos(angle), np.sin(angle)], dtype=float)
        return center + arm_half_width * direction / max(abs(direction[0]), abs(direction[1]))

    def add_hole_patch(label: str, center: np.ndarray) -> None:
        pairs_per_quadrant = 1
        if mode == "as6_c5_refined":
            target_arc = 0.5 * np.pi * hole_radius
            pairs_per_quadrant = min(4, max(1, int(np.ceil(target_arc / q4_target_h))))
        angles = np.linspace(0.0, 2.0 * np.pi, 8 * pairs_per_quadrant, endpoint=False)
        inner_points = [center + hole_radius * np.array([np.cos(a), np.sin(a)]) for a in angles]
        outer_points = [hole_patch_outer_point(label, center, a, arm_half_width) for a in angles]
        collect_straight_interface_values(outer_points, vertical_interface_x, horizontal_interface_y)
        patch_layers = 1 if mode == "as6_c5_refined" else collar_layers
        layers = layered_nodes(add_node, inner_points, outer_points, patch_layers)
        hole_nodes[label] = layers[0]
        if mode in {"as6_t6", "as6_c5_split", "as6_c5_refined"}:
            for layer in range(patch_layers):
                inside = layers[layer]
                outside = layers[layer + 1]
                for i0 in range(0, len(angles), 2):
                    i1 = (i0 + 1) % len(angles)
                    i2 = (i0 + 2) % len(angles)
                    theta0 = float(angles[i0])
                    theta2 = float(angles[i2])
                    if theta2 <= theta0:
                        theta2 += 2.0 * np.pi
                    if use_annular_sector_end_patch(label, theta0, theta2):
                        elements.append(
                            Element(
                                "AS6",
                                (
                                    inside[i0],
                                    outside[i0],
                                    inside[i1],
                                    outside[i1],
                                    inside[i2],
                                    outside[i2],
                                ),
                                0.5 * np.pi,
                                (float(center[0]), float(center[1])),
                            )
                        )
                    elif mode == "as6_c5_refined" or layer == 0:
                        elements.append(
                            Element(
                                "T6",
                                (inside[i0], inside[i1], inside[i2], outside[i0], outside[i1], outside[i2]),
                                0.5 * np.pi,
                            )
                        )
                    elif mode in {"as6_c5_split", "as6_c5_refined"}:
                        for ia, ib in ((i0, i1), (i1, i2)):
                            theta_mid = 0.5 * (float(angles[ia]) + float(angles[ib]))
                            if theta_mid < float(angles[ia]):
                                theta_mid += np.pi
                            alpha_in = layer / patch_layers
                            inner_mid = center + hole_radius * np.array([np.cos(theta_mid), np.sin(theta_mid)])
                            outer_mid = hole_patch_outer_point(label, center, theta_mid, arm_half_width)
                            mid = inner_mid + alpha_in * (outer_mid - inner_mid)
                            mid_node = add_node(mid)
                            theta_ib = float(angles[ib])
                            if theta_ib <= float(angles[ia]):
                                theta_ib += 2.0 * np.pi
                            elements.append(
                                Element(
                                    "T5",
                                    (inside[ia], mid_node, inside[ib], outside[ia], outside[ib]),
                                    theta_ib - float(angles[ia]),
                                )
                            )
                    else:
                        for ia, ib in ((i0, i1), (i1, i2)):
                            elements.append(Element("T4", (inside[ia], inside[ib], outside[ia], outside[ib]), 0.25 * np.pi))
        elif mode in {"as4_t4", "as4_t5"}:
            for layer in range(collar_layers):
                inside = layers[layer]
                outside = layers[layer + 1]
                for q in range(4):
                    i0 = 2 * q
                    i1 = (2 * q + 1) % 8
                    i2 = (2 * q + 2) % 8
                    theta0 = float(angles[i0])
                    theta2 = float(angles[i2])
                    if theta2 <= theta0:
                        theta2 += 2.0 * np.pi
                    if use_annular_sector_end_patch(label, theta0, theta2):
                        for ia, ib in ((i0, i1), (i1, i2)):
                            elements.append(
                                Element(
                                    "AS4",
                                    (inside[ia], outside[ia], outside[ib], inside[ib]),
                                    0.25 * np.pi,
                                    (float(center[0]), float(center[1])),
                                )
                            )
                    elif mode == "as4_t5" and layer == 0:
                        elements.append(
                            Element(
                                "T5",
                                (inside[i0], inside[i1], inside[i2], outside[i0], outside[i2]),
                                0.5 * np.pi,
                            )
                        )
                    else:
                        for ia, ib in ((i0, i1), (i1, i2)):
                            elements.append(Element("T4", (inside[ia], inside[ib], outside[ia], outside[ib]), 0.25 * np.pi))
        else:
            for layer in range(collar_layers):
                inside = layers[layer]
                outside = layers[layer + 1]
                for i in range(len(angles)):
                    elements.append(Element("Q4", (inside[i], outside[i], outside[(i + 1) % len(angles)], inside[(i + 1) % len(angles)])))

    for label, center in [("lower_fixed", lower), ("upper_fixed", upper), ("right_loaded", right)]:
        add_hole_patch(label, center)

    vertical_target_h = q4_target_h
    horizontal_target_h = q4_target_h
    if mode == "as6_c5_refined":
        vertical_x_values = merge_coordinate_values(np.array([0.0, 0.06]), vertical_interface_x)
        horizontal_y_values = merge_coordinate_values(np.array([0.0, 0.06]), horizontal_interface_y)
    else:
        vertical_x_values = merge_coordinate_values(square_width_values(0.0, 0.06, vertical_target_h), vertical_interface_x)
        horizontal_y_values = merge_coordinate_values(square_width_values(0.0, 0.06, horizontal_target_h), horizontal_interface_y)
    add_rect_grid(
        add_node,
        elements,
        x_values=vertical_x_values,
        y_values=np.linspace(0.06, 0.17, strip_divisions + 1),
    )
    add_rect_grid(
        add_node,
        elements,
        x_values=np.linspace(0.06, 0.17, strip_divisions + 1),
        y_values=horizontal_y_values,
    )

    add_reentrant_fillet_patch(add_node, elements, mode, collar_layers)

    used = sorted({node for element in elements for node in element.conn})
    remap = {old: new for new, old in enumerate(used)}
    compact_nodes = np.asarray([nodes[old] for old in used], dtype=float)
    compact_elements = tuple(
        Element(element.kind, tuple(remap[node] for node in element.conn), element.angle, element.center)
        for element in elements
    )
    compact_holes = {
        label: tuple(remap[node] for node in values if node in remap)
        for label, values in hole_nodes.items()
    }
    return Mesh(
        nodes=compact_nodes,
        elements=compact_elements,
        hole_nodes=compact_holes,
        metadata={
            "mode": mode,
            "N": strip_divisions,
            "hole_radius": hole_radius,
            "arm_half_width": arm_half_width,
            "inner_fillet_radius": 0.03,
            "q4_target_h": q4_target_h,
            "collar_layers": collar_layers,
            "vertical_q4_columns": len(vertical_x_values) - 1,
            "horizontal_q4_rows": len(horizontal_y_values) - 1,
            "q": 10.0,
            "thickness": 0.01,
        },
    )


def square_width_values(start: float, end: float, target_h: float) -> np.ndarray:
    width = float(end) - float(start)
    if width <= 0.0:
        raise ValueError("end must be greater than start")
    if target_h <= 0.0:
        raise ValueError("target_h must be positive")
    divisions = max(1, int(round(width / target_h)))
    return np.linspace(float(start), float(end), divisions + 1)


def merge_coordinate_values(base: np.ndarray, extra: list[float], tol: float = 1.0e-10) -> np.ndarray:
    values = [float(value) for value in np.asarray(base, dtype=float)]
    values.extend(float(value) for value in extra)
    values = sorted(values)
    merged: list[float] = []
    for value in values:
        if not merged or abs(value - merged[-1]) > tol:
            merged.append(value)
    return np.asarray(merged, dtype=float)


def collect_straight_interface_values(
    points: list[np.ndarray],
    vertical_interface_x: list[float],
    horizontal_interface_y: list[float],
) -> None:
    for point in points:
        x, y = float(point[0]), float(point[1])
        if -1.0e-10 <= x <= 0.06 + 1.0e-10 and (
            abs(y - 0.06) <= 1.0e-10 or abs(y - 0.17) <= 1.0e-10
        ):
            vertical_interface_x.append(x)
        if -1.0e-10 <= y <= 0.06 + 1.0e-10 and (
            abs(x - 0.06) <= 1.0e-10 or abs(x - 0.17) <= 1.0e-10
        ):
            horizontal_interface_y.append(y)


def layered_nodes(add_node, inner_points: list[np.ndarray], outer_points: list[np.ndarray], layer_count: int) -> list[list[int]]:
    layers: list[list[int]] = []
    for layer in range(layer_count + 1):
        alpha = layer / layer_count
        ids = []
        for inner, outer in zip(inner_points, outer_points):
            point = np.asarray(inner, dtype=float) + alpha * (np.asarray(outer, dtype=float) - np.asarray(inner, dtype=float))
            ids.append(add_node(point))
        layers.append(ids)
    return layers


def uses_exact_circular_holes(mesh: Mesh) -> bool:
    return str(mesh.metadata["mode"]) in {"as4_t5", "as6_t6", "as6_c5_split", "as6_c5_refined", "hybrid"}


def hole_patch_outer_point(label: str, center: np.ndarray, angle: float, arm_half_width: float) -> np.ndarray:
    direction = np.array([np.cos(angle), np.sin(angle)], dtype=float)
    circular = center + arm_half_width * direction
    square = center + arm_half_width * direction / max(abs(direction[0]), abs(direction[1]))
    if label == "upper_fixed" and direction[1] >= -1.0e-12:
        return circular
    if label == "right_loaded" and direction[0] >= -1.0e-12:
        return circular
    return square


def use_annular_sector_end_patch(label: str, theta0: float, theta2: float) -> bool:
    if label == "upper_fixed":
        return 0.0 <= theta0 and theta2 <= np.pi + 1.0e-12
    if label == "right_loaded":
        return theta2 <= 0.5 * np.pi + 1.0e-12 or theta0 >= 1.5 * np.pi - 1.0e-12
    return False


def add_reentrant_fillet_patch(add_node, elements: list[Element], mode: str, collar_layers: int) -> None:
    segment_count = max(1, int(collar_layers))
    for theta0, theta1, outer_point in (
        (np.pi, 5.0 * np.pi / 4.0, fillet_vertical_outer_point),
        (5.0 * np.pi / 4.0, 1.5 * np.pi, fillet_horizontal_outer_point),
    ):
        add_fillet_angular_segments(
            add_node,
            elements,
            mode=mode,
            theta0=theta0,
            theta1=theta1,
            outer_point=outer_point,
            segment_count=segment_count,
        )


def add_fillet_angular_segments(
    add_node,
    elements: list[Element],
    *,
    mode: str,
    theta0: float,
    theta1: float,
    outer_point,
    segment_count: int,
) -> None:
    center = np.array([0.09, 0.09], dtype=float)
    radius = 0.03
    for segment in range(segment_count):
        t0 = theta0 + (theta1 - theta0) * segment / segment_count
        t1 = theta0 + (theta1 - theta0) * (segment + 1) / segment_count
        tm = 0.5 * (t0 + t1)
        inner = [
            add_node(center + radius * np.array([np.cos(theta), np.sin(theta)]))
            for theta in (t0, tm, t1)
        ]
        outer = [add_node(outer_point(theta, theta0, theta1)) for theta in (t0, tm, t1)]
        angle = t1 - t0
        if mode == "as6_t6":
            elements.append(
                Element(
                    "T6",
                    (inner[0], inner[1], inner[2], outer[0], outer[1], outer[2]),
                    angle,
                )
            )
        elif mode == "as4_t5":
            elements.append(
                Element(
                    "T5",
                    (inner[0], inner[1], inner[2], outer[0], outer[2]),
                    angle,
                )
            )
        elif mode == "as4_t4":
            elements.append(Element("T4", (inner[0], inner[2], outer[0], outer[2]), angle))
        else:
            elements.append(Element("Q4", (inner[0], outer[0], outer[2], inner[2])))


def fillet_vertical_outer_point(theta: float, theta0: float, theta1: float) -> np.ndarray:
    alpha = (theta - theta0) / (theta1 - theta0)
    return np.array([0.06, 0.09 - 0.03 * alpha], dtype=float)


def fillet_horizontal_outer_point(theta: float, theta0: float, theta1: float) -> np.ndarray:
    alpha = (theta - theta0) / (theta1 - theta0)
    return np.array([0.06 + 0.03 * alpha, 0.06], dtype=float)


def transition5_has_width(inside: list[int], outside: list[int]) -> bool:
    return inside[0] != outside[0] and inside[2] != outside[2]


def add_rect_grid(
    add_node,
    elements: list[Element],
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> None:
    ids = np.empty((len(y_values), len(x_values)), dtype=int)
    for iy, y in enumerate(y_values):
        for ix, x in enumerate(x_values):
            ids[iy, ix] = add_node((float(x), float(y)))
    for iy in range(len(y_values) - 1):
        for ix in range(len(x_values) - 1):
            elements.append(
                Element(
                    "Q4",
                    (
                        int(ids[iy, ix]),
                        int(ids[iy, ix + 1]),
                        int(ids[iy + 1, ix + 1]),
                        int(ids[iy + 1, ix]),
                    ),
                )
            )


def solve_strap_case(mesh: Mesh, material: PlaneStressMaterial) -> dict[str, float | str | np.ndarray]:
    thickness = float(mesh.metadata["thickness"])
    K = assemble(mesh, material.D, thickness)
    loads = reference_strap_loads(mesh)
    prescribed = {}
    for label in ("lower_fixed", "upper_fixed"):
        for node in mesh.hole_nodes[label]:
            prescribed[2 * node] = 0.0
            prescribed[2 * node + 1] = 0.0
    result = solve_dirichlet(K, loads, prescribed)
    vm = sample_von_mises(mesh, result.displacement, material)
    strain_energy = 0.5 * float(result.displacement @ (K @ result.displacement))
    rh = float(mesh.metadata["hole_radius"])
    q = float(mesh.metadata["q"])
    total_reference_load = q * 2.0 * np.pi * rh * thickness
    circle_area = np.pi * rh**2
    if uses_exact_circular_holes(mesh):
        hole_boundary_error = 0.0
        hole_area_error = 0.0
    else:
        boundary_count = max(3, len(mesh.hole_nodes.get("right_loaded", ())))
        polygon_area = 0.5 * boundary_count * rh**2 * np.sin(2.0 * np.pi / boundary_count)
        hole_boundary_error = rh * (1.0 - np.cos(np.pi / boundary_count))
        hole_area_error = abs(polygon_area - circle_area) / circle_area
    q4_aspects = q4_aspect_ratios(mesh)
    return {
        "mesh": str(mesh.metadata["mode"]),
        "N": int(mesh.metadata["N"]),
        "nodes": len(mesh.nodes),
        "dofs": 2 * len(mesh.nodes),
        "q4_elements": sum(1 for element in mesh.elements if element.kind == "Q4"),
        "transition4_elements": sum(1 for element in mesh.elements if element.kind == "T4"),
        "transition5_elements": sum(1 for element in mesh.elements if element.kind == "T5"),
        "transition6_elements": sum(1 for element in mesh.elements if element.kind == "T6"),
        "transition_elements": sum(1 for element in mesh.elements if element.kind in {"T4", "T5", "T6"}),
        "cut_cell5_elements": sum(1 for element in mesh.elements if element.kind == "C5"),
        "cut_cell_elements": sum(1 for element in mesh.elements if element.kind.startswith("C")),
        "annular_sector4_elements": sum(1 for element in mesh.elements if element.kind == "AS4"),
        "annular_sector6_elements": sum(1 for element in mesh.elements if element.kind == "AS6"),
        "annular_sector_elements": sum(1 for element in mesh.elements if element.kind in {"AS4", "AS6"}),
        "vertical_q4_columns": int(mesh.metadata["vertical_q4_columns"]),
        "horizontal_q4_rows": int(mesh.metadata["horizontal_q4_rows"]),
        "q4_max_aspect": float(np.max(q4_aspects)) if len(q4_aspects) else float("nan"),
        "q4_mean_aspect": float(np.mean(q4_aspects)) if len(q4_aspects) else float("nan"),
        "strain_energy": strain_energy,
        "stable_solution": int(np.isfinite(strain_energy) and strain_energy > 0.0),
        "hole_boundary_error": hole_boundary_error,
        "hole_area_error": hole_area_error,
        "total_vertical_reaction": abs(float(np.sum(result.reactions[1::2]))),
        "total_reference_load": total_reference_load,
        "max_von_mises": float(np.max(vm)),
        "point_p_von_mises": max_near_point_vm(
            mesh,
            result.displacement,
            material,
            point=np.array([0.09 - 0.03 / np.sqrt(2.0), 0.09 - 0.03 / np.sqrt(2.0)]),
            radius=0.045,
        ),
        "max_loaded_hole_von_mises": max_near_hole_vm(mesh, result.displacement, material, "right_loaded"),
        "displacement": result.displacement,
    }


def q4_aspect_ratios(mesh: Mesh) -> np.ndarray:
    values = []
    for element in mesh.elements:
        if element.kind != "Q4":
            continue
        xy = mesh.nodes[list(element.conn)]
        lengths = np.array(
            [
                np.linalg.norm(xy[1] - xy[0]),
                np.linalg.norm(xy[2] - xy[1]),
                np.linalg.norm(xy[3] - xy[2]),
                np.linalg.norm(xy[0] - xy[3]),
            ],
            dtype=float,
        )
        minimum = float(np.min(lengths))
        if minimum > 1.0e-14:
            values.append(float(np.max(lengths) / minimum))
    return np.asarray(values, dtype=float)


def add_reference_errors(
    rows: list[dict[str, float | str | np.ndarray]],
    reference_rows: list[dict[str, float | str | np.ndarray]],
) -> None:
    reference = next(row for row in reference_rows if row["mesh"] == "as6_t6")
    ref_energy = float(reference["strain_energy"])
    ref_p = float(reference["point_p_von_mises"])
    ref_max = float(reference["max_von_mises"])
    for row in rows:
        row["err_energy_ref"] = abs(float(row["strain_energy"]) - ref_energy) / ref_energy
        row["err_point_p_ref"] = abs(float(row["point_p_von_mises"]) - ref_p) / ref_p
        row["err_max_vm_ref"] = abs(float(row["max_von_mises"]) - ref_max) / ref_max


def reference_strap_loads(mesh: Mesh) -> np.ndarray:
    loads = np.zeros(2 * len(mesh.nodes), dtype=float)
    q = float(mesh.metadata["q"])
    thickness = float(mesh.metadata["thickness"])
    rh = float(mesh.metadata["hole_radius"])
    center = np.array([0.20, 0.03])
    nodes = list(mesh.hole_nodes["right_loaded"])
    angles = [np.arctan2(mesh.nodes[node, 1] - center[1], mesh.nodes[node, 0] - center[0]) for node in nodes]
    order = np.argsort(np.unwrap(angles))
    ordered = [nodes[i] for i in order]
    if uses_exact_circular_holes(mesh):
        if len(ordered) % 2 != 0:
            raise ValueError("exact circular loading expects an even number of boundary nodes")
        arc_length = rh * (4.0 * np.pi / len(ordered))
        for i in range(0, len(ordered), 2):
            n0 = ordered[i]
            n1 = ordered[(i + 1) % len(ordered)]
            n2 = ordered[(i + 2) % len(ordered)]
            weights = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0]
            for node, weight in zip([n0, n1, n2], weights):
                loads[2 * node + 1] -= q * thickness * arc_length * weight
    else:
        for i, n0 in enumerate(ordered):
            n1 = ordered[(i + 1) % len(ordered)]
            length = float(np.linalg.norm(mesh.nodes[n1] - mesh.nodes[n0]))
            loads[2 * n0 + 1] -= 0.5 * q * thickness * length
            loads[2 * n1 + 1] -= 0.5 * q * thickness * length
    return loads


def assemble(mesh: Mesh, D: np.ndarray, thickness: float):
    K = lil_matrix((2 * len(mesh.nodes), 2 * len(mesh.nodes)), dtype=float)
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        if element.kind == "TRI3":
            ke = cst_stiffness(coords, D, thickness)
        elif element.kind == "Q4":
            ke = q4_stiffness(coords, D, thickness)
        elif element.kind == "T4":
            ke = transition4_stiffness(coords, D, thickness)
        elif element.kind == "T5":
            assert element.angle is not None
            ke = transition5_stiffness(coords, D, element.angle, thickness)
        elif element.kind == "T6":
            assert element.angle is not None
            ke = transition6_stiffness(coords, D, element.angle, thickness)
        elif element.kind == "AS4":
            center = element_center(element, coords[[0, 3]])
            geometry = AnnularSectorGeometry.from_nodes(center, coords[0], coords[1], coords[2], coords[3])
            ke = annular_sector_stiffness(geometry, D, thickness)
        elif element.kind == "AS6":
            geometry = AnnularSectorTrigGeometry.from_nodes(element_center(element, coords[[0, 2, 4]]), coords)
            ke = annular_sector_trig_stiffness(geometry, coords, D, thickness)
        elif element.kind.startswith("C"):
            ke = polygon_cut_cell_stiffness(coords, D, thickness)
        else:
            raise ValueError(f"unsupported element kind: {element.kind}")
        dofs = element_dofs(np.asarray(element.conn, dtype=int), 2)
        for a, ia in enumerate(dofs):
            for b, ib in enumerate(dofs):
                K[ia, ib] += ke[a, b]
    return K.tocsr()


def sample_von_mises(mesh: Mesh, displacement: np.ndarray, material: PlaneStressMaterial) -> np.ndarray:
    values = []
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        ue = displacement[element_dofs(np.asarray(element.conn, dtype=int), 2)]
        if element.kind == "TRI3":
            values.append(float(von_mises_plane_stress(material.D @ cst_strain(coords, ue))))
        elif element.kind == "Q4":
            for xi in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                for eta in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                    values.append(float(von_mises_plane_stress(material.D @ q4_strain(coords, ue, xi, eta))))
        elif element.kind == "T4":
            for xi in (0.25, 0.75):
                for s in (0.25, 0.75):
                    values.append(float(von_mises_plane_stress(material.D @ transition4_strain(coords, ue, xi, s))))
        elif element.kind == "T5":
            assert element.angle is not None
            for xi in (0.2, 0.5, 0.8):
                for s in (0.2, 0.5, 0.8):
                    values.append(float(von_mises_plane_stress(material.D @ transition5_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "T6":
            assert element.angle is not None
            for xi in (0.2, 0.5, 0.8):
                for s in (0.125, 0.375, 0.625, 0.875):
                    values.append(float(von_mises_plane_stress(material.D @ transition6_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "AS4":
            center = element_center(element, coords[[0, 3]])
            geometry = AnnularSectorGeometry.from_nodes(center, coords[0], coords[1], coords[2], coords[3])
            for xi in (0.2, 0.5, 0.8):
                for s in (0.2, 0.5, 0.8):
                    values.append(float(von_mises_plane_stress(material.D @ annular_sector_strain(xi, s, geometry, ue))))
        elif element.kind == "AS6":
            geometry = AnnularSectorTrigGeometry.from_nodes(element_center(element, coords[[0, 2, 4]]), coords)
            for xi in (0.2, 0.5, 0.8):
                for s in (0.125, 0.375, 0.625, 0.875):
                    values.append(float(von_mises_plane_stress(material.D @ annular_sector_trig_strain(xi, s, geometry, coords, ue))))
        elif element.kind.startswith("C"):
            for strain in polygon_cut_cell_sample_strains(coords, ue):
                values.append(float(von_mises_plane_stress(material.D @ strain)))
        else:
            raise ValueError(f"unsupported element kind: {element.kind}")
    return np.asarray(values, dtype=float)


def max_near_hole_vm(mesh: Mesh, displacement: np.ndarray, material: PlaneStressMaterial, label: str) -> float:
    center = {
        "lower_fixed": np.array([0.03, 0.03]),
        "upper_fixed": np.array([0.03, 0.20]),
        "right_loaded": np.array([0.20, 0.03]),
    }[label]
    values = []
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        if np.linalg.norm(np.mean(coords, axis=0) - center) > 0.055:
            continue
        ue = displacement[element_dofs(np.asarray(element.conn, dtype=int), 2)]
        if element.kind == "TRI3":
            values.append(float(von_mises_plane_stress(material.D @ cst_strain(coords, ue))))
        elif element.kind == "Q4":
            for xi in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                for eta in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                    values.append(float(von_mises_plane_stress(material.D @ q4_strain(coords, ue, xi, eta))))
        elif element.kind == "T4":
            for xi in (0.25, 0.75):
                for s in (0.25, 0.75):
                    values.append(float(von_mises_plane_stress(material.D @ transition4_strain(coords, ue, xi, s))))
        elif element.kind == "T5":
            assert element.angle is not None
            for xi in (0.2, 0.5, 0.8):
                for s in (0.2, 0.5, 0.8):
                    values.append(float(von_mises_plane_stress(material.D @ transition5_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "T6":
            assert element.angle is not None
            for xi in (0.2, 0.5, 0.8):
                for s in (0.125, 0.375, 0.625, 0.875):
                    values.append(float(von_mises_plane_stress(material.D @ transition6_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "AS4":
            center = element_center(element, coords[[0, 3]])
            geometry = AnnularSectorGeometry.from_nodes(center, coords[0], coords[1], coords[2], coords[3])
            for xi in (0.2, 0.5, 0.8):
                for s in (0.2, 0.5, 0.8):
                    values.append(float(von_mises_plane_stress(material.D @ annular_sector_strain(xi, s, geometry, ue))))
        elif element.kind == "AS6":
            geometry = AnnularSectorTrigGeometry.from_nodes(element_center(element, coords[[0, 2, 4]]), coords)
            for xi in (0.2, 0.5, 0.8):
                for s in (0.125, 0.375, 0.625, 0.875):
                    values.append(float(von_mises_plane_stress(material.D @ annular_sector_trig_strain(xi, s, geometry, coords, ue))))
        elif element.kind.startswith("C"):
            for strain in polygon_cut_cell_sample_strains(coords, ue):
                values.append(float(von_mises_plane_stress(material.D @ strain)))
        else:
            raise ValueError(f"unsupported element kind: {element.kind}")
    return float(max(values))


def max_near_point_vm(
    mesh: Mesh,
    displacement: np.ndarray,
    material: PlaneStressMaterial,
    point: np.ndarray,
    radius: float,
) -> float:
    values = []
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        if np.linalg.norm(np.mean(coords, axis=0) - point) > radius:
            continue
        ue = displacement[element_dofs(np.asarray(element.conn, dtype=int), 2)]
        if element.kind == "TRI3":
            values.append(float(von_mises_plane_stress(material.D @ cst_strain(coords, ue))))
        elif element.kind == "Q4":
            samples = [
                (-1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)),
                (1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)),
                (1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)),
                (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)),
                (0.0, 0.0),
            ]
            for xi, eta in samples:
                values.append(float(von_mises_plane_stress(material.D @ q4_strain(coords, ue, xi, eta))))
        elif element.kind == "T4":
            for xi in (0.25, 0.75):
                for s in (0.25, 0.75):
                    values.append(float(von_mises_plane_stress(material.D @ transition4_strain(coords, ue, xi, s))))
        elif element.kind == "T5":
            assert element.angle is not None
            for xi in (0.2, 0.5, 0.8):
                for s in (0.2, 0.5, 0.8):
                    values.append(float(von_mises_plane_stress(material.D @ transition5_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "T6":
            assert element.angle is not None
            for xi in (0.2, 0.5, 0.8):
                for s in (0.125, 0.375, 0.625, 0.875):
                    values.append(float(von_mises_plane_stress(material.D @ transition6_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "AS4":
            center = element_center(element, coords[[0, 3]])
            geometry = AnnularSectorGeometry.from_nodes(center, coords[0], coords[1], coords[2], coords[3])
            for xi in (0.2, 0.5, 0.8):
                for s in (0.2, 0.5, 0.8):
                    values.append(float(von_mises_plane_stress(material.D @ annular_sector_strain(xi, s, geometry, ue))))
        elif element.kind == "AS6":
            geometry = AnnularSectorTrigGeometry.from_nodes(element_center(element, coords[[0, 2, 4]]), coords)
            for xi in (0.2, 0.5, 0.8):
                for s in (0.125, 0.375, 0.625, 0.875):
                    values.append(float(von_mises_plane_stress(material.D @ annular_sector_trig_strain(xi, s, geometry, coords, ue))))
        elif element.kind.startswith("C"):
            for strain in polygon_cut_cell_sample_strains(coords, ue):
                values.append(float(von_mises_plane_stress(material.D @ strain)))
        else:
            raise ValueError(f"unsupported element kind: {element.kind}")
    return float(max(values)) if values else float("nan")


def element_value(mesh: Mesh, element: Element, displacement: np.ndarray, material: PlaneStressMaterial) -> float:
    coords = mesh.nodes[list(element.conn)]
    ue = displacement[element_dofs(np.asarray(element.conn, dtype=int), 2)]
    if element.kind == "TRI3":
        stress = material.D @ cst_strain(coords, ue)
    elif element.kind == "Q4":
        stress = material.D @ q4_strain(coords, ue, 0.0, 0.0)
    elif element.kind == "T4":
        stress = material.D @ transition4_strain(coords, ue, 0.5, 0.5)
    elif element.kind == "T5":
        assert element.angle is not None
        stress = material.D @ transition5_strain(coords, ue, element.angle, 0.5, 0.5)
    elif element.kind == "T6":
        assert element.angle is not None
        stress = material.D @ transition6_strain(coords, ue, element.angle, 0.5, 0.5)
    elif element.kind == "AS4":
        center = element_center(element, coords[[0, 3]])
        geometry = AnnularSectorGeometry.from_nodes(center, coords[0], coords[1], coords[2], coords[3])
        stress = material.D @ annular_sector_strain(0.5, 0.5, geometry, ue)
    elif element.kind == "AS6":
        geometry = AnnularSectorTrigGeometry.from_nodes(element_center(element, coords[[0, 2, 4]]), coords)
        stress = material.D @ annular_sector_trig_strain(0.5, 0.5, geometry, coords, ue)
    elif element.kind.startswith("C"):
        strains = polygon_cut_cell_sample_strains(coords, ue)
        stress = material.D @ np.mean(strains, axis=0)
    else:
        raise ValueError(f"unsupported element kind: {element.kind}")
    return float(von_mises_plane_stress(stress))


def element_polygon(mesh: Mesh, element: Element) -> np.ndarray:
    coords = mesh.nodes[list(element.conn)]
    if element.kind == "TRI3":
        return coords
    if element.kind == "Q4":
        return coords
    if element.kind.startswith("C"):
        return coords
    if element.kind == "T4":
        return np.asarray([coords[0], coords[1], coords[3], coords[2]])
    if element.kind == "T5":
        inner = coords[:3]
        outer = coords[3:]
        center = estimate_hole_center(inner)
        radius = float(np.mean(np.linalg.norm(inner - center, axis=1)))
        a0 = np.arctan2(inner[0, 1] - center[1], inner[0, 0] - center[0])
        a1 = np.arctan2(inner[2, 1] - center[1], inner[2, 0] - center[0])
        while a1 <= a0:
            a1 += 2.0 * np.pi
        theta = np.linspace(a0, a1, 24)
        arc = np.column_stack([center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta)])
        return np.vstack([arc, outer[1], outer[0]])
    if element.kind == "T6":
        inner = coords[:3]
        outer = coords[3:]
        center = estimate_hole_center(inner)
        radius = float(np.mean(np.linalg.norm(inner - center, axis=1)))
        a0 = np.arctan2(inner[0, 1] - center[1], inner[0, 0] - center[0])
        a1 = np.arctan2(inner[2, 1] - center[1], inner[2, 0] - center[0])
        while a1 <= a0:
            a1 += 2.0 * np.pi
        theta = np.linspace(a0, a1, 24)
        arc = np.column_stack([center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta)])
        return np.vstack([arc, outer[2], outer[1], outer[0]])
    if element.kind == "AS4":
        center = element_center(element, coords[[0, 3]])
        ri = float(np.mean(np.linalg.norm(coords[[0, 3]] - center, axis=1)))
        ro = float(np.mean(np.linalg.norm(coords[[1, 2]] - center, axis=1)))
        a0 = np.arctan2(coords[0, 1] - center[1], coords[0, 0] - center[0])
        a1 = np.arctan2(coords[3, 1] - center[1], coords[3, 0] - center[0])
        while a1 <= a0:
            a1 += 2.0 * np.pi
        theta = np.linspace(a0, a1, 18)
        inner_arc = np.column_stack([center[0] + ri * np.cos(theta), center[1] + ri * np.sin(theta)])
        outer_arc = np.column_stack([center[0] + ro * np.cos(theta[::-1]), center[1] + ro * np.sin(theta[::-1])])
        return np.vstack([inner_arc, outer_arc])
    if element.kind == "AS6":
        inner = coords[[0, 2, 4]]
        outer = coords[[1, 3, 5]]
        center = element_center(element, inner)
        ri = float(np.mean(np.linalg.norm(inner - center, axis=1)))
        ro = float(np.mean(np.linalg.norm(outer - center, axis=1)))
        a0 = np.arctan2(inner[0, 1] - center[1], inner[0, 0] - center[0])
        a1 = np.arctan2(inner[2, 1] - center[1], inner[2, 0] - center[0])
        while a1 <= a0:
            a1 += 2.0 * np.pi
        theta = np.linspace(a0, a1, 24)
        inner_arc = np.column_stack([center[0] + ri * np.cos(theta), center[1] + ri * np.sin(theta)])
        outer_arc = np.column_stack([center[0] + ro * np.cos(theta[::-1]), center[1] + ro * np.sin(theta[::-1])])
        return np.vstack([inner_arc, outer_arc])
    raise ValueError(f"unsupported element kind: {element.kind}")


def element_center(element: Element, fallback_points: np.ndarray) -> np.ndarray:
    if element.center is not None:
        return np.asarray(element.center, dtype=float)
    points = np.asarray(fallback_points, dtype=float)
    if points.shape[0] >= 3:
        return estimate_hole_center(points[:3])
    raise ValueError(f"{element.kind} element needs an explicit center")


def estimate_hole_center(points: np.ndarray) -> np.ndarray:
    a, b, c = points
    A = np.array(
        [
            [2.0 * (b[0] - a[0]), 2.0 * (b[1] - a[1])],
            [2.0 * (c[0] - a[0]), 2.0 * (c[1] - a[1])],
        ],
        dtype=float,
    )
    rhs = np.array(
        [
            b[0] ** 2 + b[1] ** 2 - a[0] ** 2 - a[1] ** 2,
            c[0] ** 2 + c[1] ** 2 - a[0] ** 2 - a[1] ** 2,
        ],
        dtype=float,
    )
    return np.linalg.solve(A, rhs)


def draw_meshes(meshes: tuple[Mesh, ...], titles: tuple[str, ...], stem: Path) -> None:
    fig, axes = plt.subplots(1, len(meshes), figsize=(4.4 * len(meshes), 4.6), constrained_layout=True)
    if len(meshes) == 1:
        axes = [axes]
    for ax, mesh, title in zip(axes, meshes, titles):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=10)
        for element in mesh.elements:
            poly = element_polygon(mesh, element)
            face = "#fff0cf" if element.kind == "T4" else "#e3f2d9" if element.kind in {"T5", "AS4"} else "#d9ecff" if element.kind in {"T6", "AS6"} else "#ffffff"
            edge = "#b7791f" if element.kind == "T4" else "#2f7d32" if element.kind in {"T5", "AS4"} else "#2b6cb0" if element.kind in {"T6", "AS6"} else "#555555"
            ax.add_patch(Polygon(poly, closed=True, facecolor=face, edgecolor=edge, linewidth=0.6))
        ax.scatter(mesh.nodes[:, 0], mesh.nodes[:, 1], s=5, color="#555555", zorder=4)
        ax.set_xlim(-0.012, 0.245)
        ax.set_ylim(-0.012, 0.245)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_stresses(
    q4_mesh: Mesh,
    q4_u: np.ndarray,
    hybrid_mesh: Mesh,
    hybrid_u: np.ndarray,
    material: PlaneStressMaterial,
    stem: Path,
) -> None:
    all_values = [
        element_value(mesh, element, u, material)
        for mesh, u in [(q4_mesh, q4_u), (hybrid_mesh, hybrid_u)]
        for element in mesh.elements
    ]
    vmin = float(min(all_values))
    vmax = float(np.percentile(all_values, 96.0))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.6), constrained_layout=True)
    collection = None
    for ax, mesh, u, title in zip(axes, [q4_mesh, hybrid_mesh], [q4_u, hybrid_u], ["all-Q4", "Q4 + AS6/T6 local patches"]):
        patches = []
        colors = []
        for element in mesh.elements:
            patches.append(Polygon(element_polygon(mesh, element), closed=True))
            colors.append(element_value(mesh, element, u, material))
        collection = PatchCollection(patches, cmap="viridis", edgecolor="#3f3f3f", linewidth=0.25)
        collection.set_array(np.asarray(colors))
        collection.set_clim(vmin, vmax)
        ax.add_collection(collection)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-0.012, 0.245)
        ax.set_ylim(-0.012, 0.245)
    assert collection is not None
    cbar = fig.colorbar(collection, ax=axes, shrink=0.85)
    cbar.set_label("von Mises stress")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_csv(rows: list[dict[str, float | str | np.ndarray]], path: Path) -> None:
    keys = [key for key in rows[0] if key != "displacement"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in keys})


def write_latex(rows: list[dict[str, float | str | np.ndarray]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{llrrrrrrrrrr}",
        r"\hline",
        r"Mesh & $N$ & DOF & Q4 & T4 & T5 & T6 & AS4 & AS6 & Energy & $\sigma_{vm}(P)$ & $e_P$ \\",
        r"\hline",
    ]
    for row in rows:
        name = str(row["mesh"]).replace("_", r"\_")
        lines.append(
            f"{name} & {int(row['N'])} & {int(row['dofs'])} & {int(row['q4_elements'])} & "
            f"{int(row['transition4_elements'])} & {int(row['transition5_elements'])} & {int(row['transition6_elements'])} & "
            f"{int(row['annular_sector4_elements'])} & {int(row['annular_sector6_elements'])} & "
            f"{float(row['strain_energy']):.3e} & "
            f"{float(row['point_p_von_mises']):.3e} & {float(row['err_point_p_ref']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def draw_convergence(rows: list[dict[str, float | str | np.ndarray]], stem: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), constrained_layout=True)
    for ax, metric, ylabel in zip(
        axes,
        ["err_energy_ref", "err_point_p_ref"],
        ["energy error", r"point $P$ stress error"],
    ):
        for mode, marker in (("all_q4", "o"), ("as4_t4", "v"), ("as4_t5", "^"), ("as6_t6", "s")):
            selected = [
                row
                for row in rows
                if row["mesh"] == mode and int(row.get("stable_solution", 1)) == 1
            ]
            if not selected:
                continue
            selected.sort(key=lambda row: int(row["N"]))
            h = np.asarray([1.0 / float(row["N"]) for row in selected])
            value = np.asarray([float(row[metric]) for row in selected])
            ax.loglog(h, value, marker=marker, label=mode.replace("_", "-"))
        ax.set_xlabel(r"$h=1/N$")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", color="#dddddd", linewidth=0.6)
        ax.legend(fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_point_p_errors(rows: list[dict[str, float | str | np.ndarray]], stem: Path) -> None:
    selected = [row for row in rows if int(row["N"]) in (4, 6, 9, 23)]
    fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    width = 0.20
    n_values = sorted({int(row["N"]) for row in selected})
    x = np.arange(len(n_values))
    for offset, mode in ((-1.5 * width, "all_q4"), (-0.5 * width, "as4_t4"), (0.5 * width, "as4_t5"), (1.5 * width, "as6_t6")):
        values = [
            100.0
            * float(
                next(
                    (
                        row
                        for row in selected
                        if int(row["N"]) == n
                        and row["mesh"] == mode
                        and int(row.get("stable_solution", 1)) == 1
                    ),
                    {"err_point_p_ref": float("nan")},
                )["err_point_p_ref"]
            )
            for n in n_values
        ]
        ax.bar(x + offset, values, width, label=mode.replace("_", "-"))
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in n_values])
    ax.set_xlabel("mesh layer N")
    ax.set_ylabel(r"point $P$ stress error (%)")
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.6)
    ax.legend(fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
