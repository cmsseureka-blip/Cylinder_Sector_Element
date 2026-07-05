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
from plate_element.elements import q4_stiffness, q4_strain  # noqa: E402
from plate_element.material import PlaneStressMaterial  # noqa: E402
from plate_element.post import von_mises_plane_stress  # noqa: E402
from plate_element.solver import element_dofs, solve_dirichlet  # noqa: E402
from plate_element.transition import (  # noqa: E402
    transition4c_stiffness,
    transition4c_strain,
    transition4_stiffness,
    transition4_strain,
    transition5_stiffness,
    transition5_strain,
    transition6_stiffness,
    transition6_strain,
    transition6c_stiffness,
    transition6c_strain,
    transition6r_stiffness,
    transition6r_strain,
)

OUT = ROOT / "output" / "fig16_tool_jig"


@dataclass(frozen=True)
class Element:
    kind: str
    conn: tuple[int, ...]
    angle: float | None = None
    s_mid: float | None = None


@dataclass(frozen=True)
class MixedMesh:
    nodes: np.ndarray
    elements: tuple[Element, ...]
    metadata: dict[str, float | int | str]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    stored = {}
    for nu in (0.0, 0.3):
        material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=nu)
        for n_layers in (1, 2, 4, 8):
            for mode in ("all_q4", "hybrid"):
                mesh = build_tool_jig_mesh(mode=mode, n_layers=n_layers)
                result = solve_tool_jig(mesh, material)
                rows.append(result)
                if nu == 0.3 and n_layers in (1, 2, 4):
                    stored[(mode, n_layers)] = (mesh, result["displacement"], material)
                print({key: value for key, value in result.items() if key != "displacement"})

    write_csv(rows, OUT / "fig16_tool_jig_q4_vs_hybrid.csv")
    write_latex(rows, OUT / "fig16_tool_jig_q4_vs_hybrid_table.tex")
    draw_mesh_pair(stored[("all_q4", 1)][0], stored[("hybrid", 1)][0], OUT / "fig16_tool_jig_mesh_N1")
    draw_mesh_pair(stored[("all_q4", 2)][0], stored[("hybrid", 2)][0], OUT / "fig16_tool_jig_mesh_N2")
    draw_stress_pair(
        stored[("all_q4", 4)][0],
        stored[("all_q4", 4)][1],
        stored[("hybrid", 4)][0],
        stored[("hybrid", 4)][1],
        stored[("hybrid", 4)][2],
        OUT / "fig16_tool_jig_stress_N4_nu03",
    )


def build_tool_jig_mesh(
    mode: str,
    n_layers: int,
    *,
    cap_subdivisions_per_side: int | None = None,
    cap_radial_layers_multiplier: float = 2.0,
    x_divisions_multiplier: int = 6,
    radial_power: float = 1.0,
) -> MixedMesh:
    requested_mode = mode
    if mode == "hybrid":
        mode = "t5"
    if mode not in {
        "all_q4",
        "t4",
        "t5",
        "t6",
        "t6r",
        "t4ns",
        "t4cns",
        "t4cnsq",
        "t6cns",
        "t6cnsq",
        "t5ns",
        "t6ns",
        "cut_q4",
    }:
        raise ValueError(
            "mode must be all_q4, t4, t5, t6, t6r, t4ns, t4cns, t4cnsq, "
            "t6cns, t6cnsq, t5ns, t6ns, or cut_q4"
        )
    if n_layers < 1:
        raise ValueError("n_layers must be positive")
    if cap_subdivisions_per_side is None:
        cap_subdivisions_per_side = max(1, n_layers // 2)
    if cap_subdivisions_per_side < 1:
        raise ValueError("cap_subdivisions_per_side must be positive")
    if x_divisions_multiplier < 1:
        raise ValueError("x_divisions_multiplier must be positive")
    if cap_radial_layers_multiplier < 1.0:
        raise ValueError("cap_radial_layers_multiplier must be at least 1")
    if radial_power <= 0.0:
        raise ValueError("radial_power must be positive")
    cap_radial_layers = max(n_layers, int(round(cap_radial_layers_multiplier * n_layers)))

    length = 25.0
    height = 9.0
    radius = 2.0
    left_center = np.array([5.0, 4.5])
    right_center = np.array([20.0, 4.5])

    nodes: list[tuple[float, float]] = []
    node_map: dict[tuple[float, float], int] = {}
    elements: list[Element] = []

    def add_node(point: np.ndarray | tuple[float, float]) -> int:
        x, y = np.asarray(point, dtype=float)
        key = (round(float(x), 10), round(float(y), 10))
        if key not in node_map:
            node_map[key] = len(nodes)
            nodes.append((float(x), float(y)))
        return node_map[key]

    if mode == "cut_q4":
        add_uniform_cut_cell_slot_mesh(
            add_node=add_node,
            elements=elements,
            left_center=left_center,
            right_center=right_center,
            radius=radius,
            n_layers=n_layers,
            length=length,
            height=height,
        )
    elif mode in {"t4cns", "t4cnsq", "t6cns", "t6cnsq"}:
        add_corner_no_sweep_slot_mesh(
            add_node=add_node,
            elements=elements,
            transition_mode=mode,
            left_center=left_center,
            right_center=right_center,
            radius=radius,
            n_layers=n_layers,
            length=length,
            height=height,
            x_divisions_multiplier=x_divisions_multiplier,
            radial_power=radial_power,
        )
    elif mode in {"t4ns", "t5ns", "t6ns"}:
        add_no_sweep_slot_mesh(
            add_node=add_node,
            elements=elements,
            transition_mode=mode,
            left_center=left_center,
            right_center=right_center,
            radius=radius,
            n_layers=n_layers,
            length=length,
            height=height,
            cap_subdivisions_per_side=cap_subdivisions_per_side,
            x_divisions_multiplier=x_divisions_multiplier,
            radial_power=radial_power,
        )
    else:
        add_cap_region(
            add_node=add_node,
            elements=elements,
            center=left_center,
            theta_start=0.5 * np.pi,
            theta_end=1.5 * np.pi,
            radius=radius,
            n_layers=cap_radial_layers,
            mode=mode,
            bounds=(0.0, 5.0, 0.0, height),
            cap_subdivisions_per_side=cap_subdivisions_per_side,
            radial_power=radial_power,
        )
        add_cap_region(
            add_node=add_node,
            elements=elements,
            center=right_center,
            theta_start=-0.5 * np.pi,
            theta_end=0.5 * np.pi,
            radius=radius,
            n_layers=cap_radial_layers,
            mode=mode,
            bounds=(20.0, length, 0.0, height),
            cap_subdivisions_per_side=cap_subdivisions_per_side,
            radial_power=radial_power,
        )

        target_h = 2.5 / cap_radial_layers
        x_values = uniform_interval_by_size(5.0, 20.0, target_h)
        add_rect_grid(
            add_node=add_node,
            elements=elements,
            x_values=x_values,
            y_values=graded_interval(6.5, 9.0, cap_radial_layers, radial_power, cluster="start"),
        )
        add_rect_grid(
            add_node=add_node,
            elements=elements,
            x_values=x_values,
            y_values=graded_interval(0.0, 2.5, cap_radial_layers, radial_power, cluster="end"),
        )

    used = sorted({node for element in elements for node in element.conn})
    remap = {old: new for new, old in enumerate(used)}
    compact_nodes = np.asarray([nodes[old] for old in used], dtype=float)
    compact_elements = tuple(
        Element(element.kind, tuple(remap[node] for node in element.conn), element.angle, element.s_mid)
        for element in elements
    )
    return MixedMesh(
        nodes=compact_nodes,
        elements=compact_elements,
        metadata={
            "mode": requested_mode,
            "transition_mode": mode,
            "N": n_layers,
            "length": length,
            "height": height,
            "radius": radius,
            "q": 20.0,
            "thickness": 0.01,
            "cap_subdivisions_per_side": cap_subdivisions_per_side,
            "cap_radial_layers": cap_radial_layers,
            "x_divisions_multiplier": x_divisions_multiplier,
            "radial_power": radial_power,
        },
    )


def add_cap_region(
    add_node,
    elements: list[Element],
    center: np.ndarray,
    theta_start: float,
    theta_end: float,
    radius: float,
    n_layers: int,
    mode: str,
    bounds: tuple[float, float, float, float],
    cap_subdivisions_per_side: int,
    radial_power: float,
) -> dict[str, list[int]]:
    theta_values = cap_theta_values(
        center,
        theta_start,
        theta_end,
        n_layers,
        bounds,
        cap_subdivisions_per_side,
        include_midpoints=mode in {"t6", "t6r"},
    )
    theta_count = len(theta_values) - 1
    grid: list[list[int]] = []
    for i in range(n_layers + 1):
        row = []
        xi = (i / n_layers) ** radial_power
        for theta in theta_values:
            inner = center + radius * np.array([np.cos(theta), np.sin(theta)])
            outer = ray_box_intersection(center, theta, bounds)
            row.append(add_node(inner + xi * (outer - inner)))
        grid.append(row)

    if mode == "t4":
        for j in range(theta_count):
            elements.append(
                Element(
                    "T4",
                    (
                        grid[0][j],
                        grid[0][j + 1],
                        grid[1][j],
                        grid[1][j + 1],
                    ),
                )
            )
        first_layer = 1
    elif mode == "t5":
        for j in range(theta_count):
            theta_mid = 0.5 * (theta_values[j] + theta_values[j + 1])
            mid_node = add_node(center + radius * np.array([np.cos(theta_mid), np.sin(theta_mid)]))
            angle = float(theta_values[j + 1] - theta_values[j])
            elements.append(
                Element(
                    "T5",
                    (
                        grid[0][j],
                        mid_node,
                        grid[0][j + 1],
                        grid[1][j],
                        grid[1][j + 1],
                    ),
                    angle,
                )
            )
        first_layer = 1
    elif mode == "t6":
        for j in range(0, theta_count, 2):
            angle = float(theta_values[j + 2] - theta_values[j])
            elements.append(
                Element(
                    "T6",
                    (
                        grid[0][j],
                        grid[0][j + 1],
                        grid[0][j + 2],
                        grid[1][j],
                        grid[1][j + 1],
                        grid[1][j + 2],
                    ),
                    angle,
                )
            )
        first_layer = 1
    elif mode == "t6r":
        for j in range(0, theta_count, 2):
            angle = float(theta_values[j + 2] - theta_values[j])
            s_mid = float((theta_values[j + 1] - theta_values[j]) / angle)
            elements.append(
                Element(
                    "T6R",
                    (
                        grid[0][j],
                        grid[0][j + 1],
                        grid[0][j + 2],
                        grid[1][j],
                        grid[1][j + 1],
                        grid[1][j + 2],
                    ),
                    angle,
                    s_mid,
                )
            )
        first_layer = 1
    else:
        first_layer = 0

    for i in range(first_layer, n_layers):
        for j in range(theta_count):
            elements.append(
                Element(
                    "Q4",
                    (
                        grid[i][j],
                        grid[i + 1][j],
                        grid[i + 1][j + 1],
                        grid[i][j + 1],
                    ),
                )
            )

    return None


def add_uniform_cut_cell_slot_mesh(
    *,
    add_node,
    elements: list[Element],
    left_center: np.ndarray,
    right_center: np.ndarray,
    radius: float,
    n_layers: int,
    length: float,
    height: float,
) -> None:
    h = radius / n_layers
    x_values = np.linspace(0.0, length, int(round(length / h)) + 1)
    y_values = np.linspace(0.0, height, int(round(height / h)) + 1)

    for ix in range(len(x_values) - 1):
        for iy in range(len(y_values) - 1):
            x0, x1 = float(x_values[ix]), float(x_values[ix + 1])
            y0, y1 = float(y_values[iy]), float(y_values[iy + 1])
            corners = np.array(
                [
                    [x0, y0],
                    [x1, y0],
                    [x1, y1],
                    [x0, y1],
                ],
                dtype=float,
            )
            center = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=float)
            if all(inside_tool_slot(point, left_center, right_center, radius) for point in corners) and inside_tool_slot(
                center, left_center, right_center, radius
            ):
                continue

            cap_center = cut_cap_center_for_cell(corners, left_center, right_center, radius)
            if cap_center is None:
                elements.append(
                    Element(
                        "Q4",
                        (
                            add_node(corners[0]),
                            add_node(corners[1]),
                            add_node(corners[2]),
                            add_node(corners[3]),
                        ),
                    )
                )
                continue

            poly = square_outside_circle_cut_polygon(corners, cap_center, radius)
            if len(poly) < 4:
                continue
            conn = tuple(add_node(point) for point in poly)
            elements.append(Element(f"C{len(conn)}", conn))


def inside_tool_slot(
    point: np.ndarray,
    left_center: np.ndarray,
    right_center: np.ndarray,
    radius: float,
) -> bool:
    x, y = np.asarray(point, dtype=float)
    inside_rect = left_center[0] <= x <= right_center[0] and left_center[1] - radius <= y <= left_center[1] + radius
    inside_left = np.linalg.norm(np.array([x, y]) - left_center) <= radius and x <= left_center[0] + 1.0e-12
    inside_right = np.linalg.norm(np.array([x, y]) - right_center) <= radius and x >= right_center[0] - 1.0e-12
    return bool(inside_rect or inside_left or inside_right)


def cut_cap_center_for_cell(
    corners: np.ndarray,
    left_center: np.ndarray,
    right_center: np.ndarray,
    radius: float,
) -> np.ndarray | None:
    for cap_center, side in ((left_center, -1.0), (right_center, 1.0)):
        if side < 0.0 and np.min(corners[:, 0]) > cap_center[0] + 1.0e-12:
            continue
        if side > 0.0 and np.max(corners[:, 0]) < cap_center[0] - 1.0e-12:
            continue
        distances = np.linalg.norm(corners - cap_center, axis=1) - radius
        if np.min(distances) < -1.0e-12 and np.max(distances) > 1.0e-12:
            return cap_center
    return None


def square_outside_circle_cut_polygon(
    corners: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> np.ndarray:
    points: list[np.ndarray] = []
    intersections: list[np.ndarray] = []
    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        d0 = float(np.linalg.norm(p0 - center) - radius)
        if d0 >= -1.0e-12:
            append_unique_point(points, p0)
        for point in segment_circle_intersections(p0, p1, center, radius):
            append_unique_point(points, point)
            append_unique_point(intersections, point)

    if len(intersections) >= 2:
        p0 = intersections[0]
        p1 = intersections[1]
        midpoint = circle_arc_midpoint_inside_box(p0, p1, center, radius, corners)
        inserted = False
        for index in range(len(points)):
            a = points[index]
            b = points[(index + 1) % len(points)]
            if (same_point(a, p0) and same_point(b, p1)) or (same_point(a, p1) and same_point(b, p0)):
                points.insert(index + 1, midpoint)
                inserted = True
                break
        if not inserted:
            points.append(midpoint)

    poly = np.asarray(points, dtype=float)
    if len(poly) < 3:
        return poly
    return order_polygon_vertices(poly)


def segment_circle_intersections(
    p0: np.ndarray,
    p1: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> list[np.ndarray]:
    d = p1 - p0
    f = p0 - center
    a = float(d @ d)
    b = 2.0 * float(f @ d)
    c = float(f @ f) - radius * radius
    discriminant = b * b - 4.0 * a * c
    if discriminant <= 1.0e-14:
        return []
    root = float(np.sqrt(discriminant))
    values = sorted(((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)))
    return [p0 + t * d for t in values if 1.0e-10 < t < 1.0 - 1.0e-10]


def circle_arc_midpoint_inside_box(
    p0: np.ndarray,
    p1: np.ndarray,
    center: np.ndarray,
    radius: float,
    box: np.ndarray,
) -> np.ndarray:
    a0 = float(np.arctan2(p0[1] - center[1], p0[0] - center[0]))
    a1 = float(np.arctan2(p1[1] - center[1], p1[0] - center[0]))
    candidates = []
    for start, end in ((a0, a1), (a1, a0)):
        while end <= start:
            end += 2.0 * np.pi
        angle = 0.5 * (start + end)
        point = center + radius * np.array([np.cos(angle), np.sin(angle)], dtype=float)
        inside_box = (
            np.min(box[:, 0]) - 1.0e-9 <= point[0] <= np.max(box[:, 0]) + 1.0e-9
            and np.min(box[:, 1]) - 1.0e-9 <= point[1] <= np.max(box[:, 1]) + 1.0e-9
        )
        candidates.append((inside_box, point))
    for inside, point in candidates:
        if inside:
            return point
    return candidates[0][1]


def append_unique_point(points: list[np.ndarray], point: np.ndarray) -> None:
    if not any(same_point(existing, point) for existing in points):
        points.append(np.asarray(point, dtype=float))


def same_point(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) <= 1.0e-9)


def order_polygon_vertices(points: np.ndarray) -> np.ndarray:
    centroid = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    ordered = points[np.argsort(angles)]
    area = 0.5 * float(
        np.dot(ordered[:, 0], np.roll(ordered[:, 1], -1)) - np.dot(ordered[:, 1], np.roll(ordered[:, 0], -1))
    )
    if area < 0.0:
        ordered = ordered[::-1]
    return ordered


def add_corner_no_sweep_slot_mesh(
    *,
    add_node,
    elements: list[Element],
    transition_mode: str,
    left_center: np.ndarray,
    right_center: np.ndarray,
    radius: float,
    n_layers: int,
    length: float,
    height: float,
    x_divisions_multiplier: int,
    radial_power: float,
) -> None:
    y_bottom = left_center[1] - radius
    y_top = left_center[1] + radius
    left_box = left_center[0] - radius
    right_box = right_center[0] + radius
    target_h = (height - y_top) / n_layers
    cap_segments = min(4, max(1, int(np.ceil(0.5 * n_layers))))

    size_driven = transition_mode.endswith("q")
    corner_patch_builder = add_corner_transition6c_patch if transition_mode.startswith("t6cns") else add_corner_transition4c_patch
    corner_args = {"target_h": target_h} if size_driven else {"segments": cap_segments}

    left_top = corner_patch_builder(
        add_node,
        elements,
        center=left_center,
        radius=radius,
        theta_start=0.5 * np.pi,
        theta_end=np.pi,
        **corner_args,
    )
    left_bottom = corner_patch_builder(
        add_node,
        elements,
        center=left_center,
        radius=radius,
        theta_start=np.pi,
        theta_end=1.5 * np.pi,
        **corner_args,
    )
    right_bottom = corner_patch_builder(
        add_node,
        elements,
        center=right_center,
        radius=radius,
        theta_start=-0.5 * np.pi,
        theta_end=0.0,
        **corner_args,
    )
    right_top = corner_patch_builder(
        add_node,
        elements,
        center=right_center,
        radius=radius,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
        **corner_args,
    )

    side_divisions = divisions_for_size(left_box, target_h)
    left_y = merge_sorted_values(left_bottom["y"], left_top["y"])
    right_y = merge_sorted_values(right_bottom["y"], right_top["y"])
    top_y = graded_interval(y_top, height, n_layers, radial_power, cluster="start")
    bottom_y = graded_interval(0.0, y_bottom, n_layers, radial_power, cluster="end")
    center_x = uniform_interval_by_size(left_center[0], right_center[0], target_h)
    left_outer_x = no_sweep_interval(0.0, left_box, side_divisions)
    right_outer_x = no_sweep_interval(right_box, length, divisions_for_size(length - right_box, target_h))
    for x_values in (left_outer_x, left_top["x"], center_x, right_top["x"], right_outer_x):
        add_rect_grid(
            add_node=add_node,
            elements=elements,
            x_values=x_values,
            y_values=top_y,
        )
    for x_values in (left_outer_x, left_bottom["x"], center_x, right_bottom["x"], right_outer_x):
        add_rect_grid(
            add_node=add_node,
            elements=elements,
            x_values=x_values,
            y_values=bottom_y,
        )
    add_rect_grid(
        add_node=add_node,
        elements=elements,
        x_values=no_sweep_interval(0.0, left_box, side_divisions),
        y_values=left_y,
    )
    add_rect_grid(
        add_node=add_node,
        elements=elements,
        x_values=no_sweep_interval(right_box, length, side_divisions),
        y_values=right_y,
    )


def add_corner_transition4c_patch(
    add_node,
    elements: list[Element],
    *,
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    segments: int | None = None,
    target_h: float | None = None,
) -> dict[str, np.ndarray]:
    theta_values, x_values, y_values = corner_patch_grid(
        center=center,
        radius=radius,
        theta_start=theta_start,
        theta_end=theta_end,
        segments=segments,
        target_h=target_h,
    )
    points = np.asarray(
        [center + radius * np.array([np.cos(theta), np.sin(theta)]) for theta in theta_values],
        dtype=float,
    )
    boundary_cells: set[tuple[int, int]] = set()

    for j in range(len(theta_values) - 1):
        p0 = points[j]
        p1 = points[j + 1]
        theta_mid = 0.5 * (theta_values[j] + theta_values[j + 1])
        p_mid = center + radius * np.array([np.cos(theta_mid), np.sin(theta_mid)])
        corner = (
            min(p0[0], p1[0]) if np.cos(theta_mid) < 0.0 else max(p0[0], p1[0]),
            min(p0[1], p1[1]) if np.sin(theta_mid) < 0.0 else max(p0[1], p1[1]),
        )
        inner = [add_node(p0), add_node(p_mid), add_node(p1)]
        corner_node = add_node(corner)
        elements.append(
            Element(
                "T4C",
                (inner[0], inner[1], inner[2], corner_node),
                abs(float(theta_values[j + 1] - theta_values[j])),
            )
        )
        ix = interval_index(x_values, min(p0[0], p1[0]), max(p0[0], p1[0]))
        iy = interval_index(y_values, min(p0[1], p1[1]), max(p0[1], p1[1]))
        boundary_cells.add((ix, iy))

    for ix in range(len(x_values) - 1):
        for iy in range(len(y_values) - 1):
            if (ix, iy) in boundary_cells:
                continue
            xc = 0.5 * (x_values[ix] + x_values[ix + 1])
            yc = 0.5 * (y_values[iy] + y_values[iy + 1])
            if np.linalg.norm(np.array([xc, yc]) - center) <= radius:
                continue
            add_q4_cell(
                add_node,
                elements,
                x_values[ix],
                x_values[ix + 1],
                y_values[iy],
                y_values[iy + 1],
            )
    return {"x": x_values, "y": y_values}


def add_corner_transition6c_patch(
    add_node,
    elements: list[Element],
    *,
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    segments: int | None = None,
    target_h: float | None = None,
) -> dict[str, np.ndarray]:
    theta_values, base_x_values, base_y_values = corner_patch_grid(
        center=center,
        radius=radius,
        theta_start=theta_start,
        theta_end=theta_end,
        segments=segments,
        target_h=target_h,
    )
    points = np.asarray(
        [center + radius * np.array([np.cos(theta), np.sin(theta)]) for theta in theta_values],
        dtype=float,
    )
    edge_midpoints: list[np.ndarray] = []
    boundary_boxes: list[tuple[float, float, float, float]] = []

    for j in range(len(theta_values) - 1):
        p0 = points[j]
        p1 = points[j + 1]
        theta_mid = 0.5 * (theta_values[j] + theta_values[j + 1])
        p_mid = center + radius * np.array([np.cos(theta_mid), np.sin(theta_mid)])
        corner = np.array(
            [
                min(p0[0], p1[0]) if np.cos(theta_mid) < 0.0 else max(p0[0], p1[0]),
                min(p0[1], p1[1]) if np.sin(theta_mid) < 0.0 else max(p0[1], p1[1]),
            ],
            dtype=float,
        )
        mid0 = 0.5 * (p0 + corner)
        mid1 = 0.5 * (p1 + corner)
        edge_midpoints.extend([mid0, mid1])
        inner = [add_node(p0), add_node(p_mid), add_node(p1)]
        corner_node = add_node(corner)
        mid0_node = add_node(mid0)
        mid1_node = add_node(mid1)
        elements.append(
            Element(
                "T6C",
                (inner[0], inner[1], inner[2], corner_node, mid0_node, mid1_node),
                abs(float(theta_values[j + 1] - theta_values[j])),
            )
        )
        boundary_boxes.append((min(p0[0], p1[0]), max(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[1], p1[1])))

    midpoint_array = np.asarray(edge_midpoints, dtype=float).reshape(-1, 2)
    x_values = merge_sorted_values(base_x_values, midpoint_array[:, 0])
    y_values = merge_sorted_values(base_y_values, midpoint_array[:, 1])

    for ix in range(len(x_values) - 1):
        for iy in range(len(y_values) - 1):
            x0, x1 = x_values[ix], x_values[ix + 1]
            y0, y1 = y_values[iy], y_values[iy + 1]
            xc = 0.5 * (x0 + x1)
            yc = 0.5 * (y0 + y1)
            if any(
                box_x0 - 1.0e-10 <= xc <= box_x1 + 1.0e-10
                and box_y0 - 1.0e-10 <= yc <= box_y1 + 1.0e-10
                for box_x0, box_x1, box_y0, box_y1 in boundary_boxes
            ):
                continue
            if np.linalg.norm(np.array([xc, yc]) - center) <= radius:
                continue
            add_q4_cell(add_node, elements, x0, x1, y0, y1)
    return {"x": x_values, "y": y_values}


def corner_patch_grid(
    *,
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    segments: int | None,
    target_h: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if target_h is None:
        if segments is None:
            raise ValueError("either segments or target_h must be provided")
        theta_values = np.linspace(float(theta_start), float(theta_end), int(segments) + 1)
        points = np.asarray(
            [center + radius * np.array([np.cos(theta), np.sin(theta)]) for theta in theta_values],
            dtype=float,
        )
        return theta_values, merge_sorted_values(points[:, 0]), merge_sorted_values(points[:, 1])

    if target_h <= 0.0:
        raise ValueError("target_h must be positive")
    theta_values = corner_theta_values_by_q4_size(center, radius, theta_start, theta_end, target_h)
    theta_mid = 0.5 * (theta_values[0] + theta_values[-1])
    sx = 1.0 if np.cos(theta_mid) >= 0.0 else -1.0
    sy = 1.0 if np.sin(theta_mid) >= 0.0 else -1.0
    x0 = center[0] if sx > 0.0 else center[0] - radius
    x1 = center[0] + radius if sx > 0.0 else center[0]
    y0 = center[1] if sy > 0.0 else center[1] - radius
    y1 = center[1] + radius if sy > 0.0 else center[1]
    base_x_values = uniform_interval_by_size(x0, x1, target_h)
    base_y_values = uniform_interval_by_size(y0, y1, target_h)
    points = np.asarray(
        [center + radius * np.array([np.cos(theta), np.sin(theta)]) for theta in theta_values],
        dtype=float,
    )
    x_values = merge_sorted_values(base_x_values, points[:, 0])
    y_values = merge_sorted_values(base_y_values, points[:, 1])
    return theta_values, x_values, y_values


def corner_theta_values_by_q4_size(
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    target_h: float,
) -> np.ndarray:
    start, end = normalize_increasing_angles([float(theta_start), float(theta_end)])
    mid = 0.5 * (start + end)
    sx = 1.0 if np.cos(mid) >= 0.0 else -1.0
    sy = 1.0 if np.sin(mid) >= 0.0 else -1.0
    x0 = center[0] if sx > 0.0 else center[0] - radius
    x1 = center[0] + radius if sx > 0.0 else center[0]
    y0 = center[1] if sy > 0.0 else center[1] - radius
    y1 = center[1] + radius if sy > 0.0 else center[1]
    x_values = uniform_interval_by_size(x0, x1, target_h)
    y_values = uniform_interval_by_size(y0, y1, target_h)

    angles = [start, end]
    for x in x_values[1:-1]:
        dx = (float(x) - float(center[0])) / float(radius)
        if abs(dx) <= 1.0:
            dy = sy * np.sqrt(max(0.0, 1.0 - dx * dx))
            angles.append(np.arctan2(dy, dx))
    for y in y_values[1:-1]:
        dy = (float(y) - float(center[1])) / float(radius)
        if abs(dy) <= 1.0:
            dx = sx * np.sqrt(max(0.0, 1.0 - dy * dy))
            angles.append(np.arctan2(dy, dx))

    normalized = []
    for angle in angles:
        value = float(angle)
        while value < start - 1.0e-12:
            value += 2.0 * np.pi
        while value > end + 1.0e-12:
            value -= 2.0 * np.pi
        if start - 1.0e-10 <= value <= end + 1.0e-10:
            normalized.append(value)

    normalized.sort()
    unique = []
    for value in normalized:
        if not unique or abs(value - unique[-1]) > 1.0e-9:
            unique.append(value)
    return np.asarray(unique, dtype=float)


def merge_sorted_values(*arrays: np.ndarray) -> np.ndarray:
    values: list[float] = []
    for array in arrays:
        values.extend(float(value) for value in np.asarray(array, dtype=float).reshape(-1))
    return np.asarray(sorted({round(value, 10) for value in values}), dtype=float)


def interval_index(values: np.ndarray, start: float, end: float) -> int:
    rounded = [round(float(value), 10) for value in values]
    i0 = rounded.index(round(float(start), 10))
    i1 = rounded.index(round(float(end), 10))
    if i1 - i0 != 1:
        raise ValueError("transition4c boundary segment must span one grid interval")
    return i0


def add_q4_cell(
    add_node,
    elements: list[Element],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> None:
    elements.append(
        Element(
            "Q4",
            (
                add_node((x0, y0)),
                add_node((x1, y0)),
                add_node((x1, y1)),
                add_node((x0, y1)),
            ),
        )
    )


def add_no_sweep_slot_mesh(
    *,
    add_node,
    elements: list[Element],
    transition_mode: str,
    left_center: np.ndarray,
    right_center: np.ndarray,
    radius: float,
    n_layers: int,
    length: float,
    height: float,
    cap_subdivisions_per_side: int,
    x_divisions_multiplier: int,
    radial_power: float,
) -> None:
    y_bottom = left_center[1] - radius
    y_top = left_center[1] + radius
    left_cut = left_center[0] - radius - 0.5
    right_cut = right_center[0] + radius + 0.5
    cap_segments = max(2, 2 * cap_subdivisions_per_side)
    target_h = (height - y_top) / n_layers

    if transition_mode == "t4ns":
        cap_builder = add_no_sweep_cap_transition4
    elif transition_mode == "t5ns":
        cap_builder = add_no_sweep_cap_transition5
    else:
        cap_builder = add_no_sweep_cap_transition6

    left_outer_y = cap_builder(
        add_node,
        elements,
        center=left_center,
        radius=radius,
        theta_start=0.5 * np.pi,
        theta_end=1.5 * np.pi,
        outer_x=left_cut,
        outer_y_start=y_top,
        outer_y_end=y_bottom,
        segments=cap_segments,
    )
    right_outer_y = cap_builder(
        add_node,
        elements,
        center=right_center,
        radius=radius,
        theta_start=-0.5 * np.pi,
        theta_end=0.5 * np.pi,
        outer_x=right_cut,
        outer_y_start=y_bottom,
        outer_y_end=y_top,
        segments=cap_segments,
    )

    side_divisions = divisions_for_size(left_cut, target_h)
    left_x = no_sweep_interval(0.0, left_cut, side_divisions)
    left_transition_x = np.asarray([left_cut, left_center[0]], dtype=float)
    center_x = uniform_interval_by_size(left_center[0], right_center[0], target_h)
    right_transition_x = np.asarray([right_center[0], right_cut], dtype=float)
    right_x = no_sweep_interval(right_cut, length, divisions_for_size(length - right_cut, target_h))
    x_blocks = (left_x, left_transition_x, center_x, right_transition_x, right_x)
    top_y = graded_interval(y_top, height, n_layers, radial_power, cluster="start")
    bottom_y = graded_interval(0.0, y_bottom, n_layers, radial_power, cluster="end")

    for x_values in x_blocks:
        add_rect_grid(
            add_node=add_node,
            elements=elements,
            x_values=x_values,
            y_values=top_y,
        )
        add_rect_grid(
            add_node=add_node,
            elements=elements,
            x_values=x_values,
            y_values=bottom_y,
        )

    add_rect_grid(
        add_node=add_node,
        elements=elements,
        x_values=left_x,
        y_values=np.asarray(sorted(set(np.round(left_outer_y, 10))), dtype=float),
    )
    add_rect_grid(
        add_node=add_node,
        elements=elements,
        x_values=right_x,
        y_values=np.asarray(sorted(set(np.round(right_outer_y, 10))), dtype=float),
    )


def add_no_sweep_cap_transition4(
    add_node,
    elements: list[Element],
    *,
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    outer_x: float,
    outer_y_start: float,
    outer_y_end: float,
    segments: int,
) -> np.ndarray:
    theta_values = np.linspace(float(theta_start), float(theta_end), int(segments) + 1)
    outer_y_values = np.linspace(float(outer_y_start), float(outer_y_end), len(theta_values))
    for j in range(len(theta_values) - 1):
        local_theta = theta_values[j : j + 2]
        local_outer_y = outer_y_values[j : j + 2]
        inner = [
            add_node(center + radius * np.array([np.cos(theta), np.sin(theta)]))
            for theta in local_theta
        ]
        outer = [add_node((outer_x, y)) for y in local_outer_y]
        elements.append(Element("T4", (inner[0], inner[1], outer[0], outer[1])))
    return outer_y_values


def add_no_sweep_cap_transition5(
    add_node,
    elements: list[Element],
    *,
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    outer_x: float,
    outer_y_start: float,
    outer_y_end: float,
    segments: int,
) -> np.ndarray:
    theta_values = np.linspace(float(theta_start), float(theta_end), 2 * int(segments) + 1)
    outer_y_values = np.linspace(float(outer_y_start), float(outer_y_end), int(segments) + 1)
    for segment in range(int(segments)):
        local_theta = theta_values[2 * segment : 2 * segment + 3]
        local_outer_y = outer_y_values[segment : segment + 2]
        inner = [
            add_node(center + radius * np.array([np.cos(theta), np.sin(theta)]))
            for theta in local_theta
        ]
        outer = [add_node((outer_x, y)) for y in local_outer_y]
        elements.append(
            Element(
                "T5",
                (inner[0], inner[1], inner[2], outer[0], outer[1]),
                float(local_theta[-1] - local_theta[0]),
            )
        )
    return outer_y_values


def add_no_sweep_cap_transition6(
    add_node,
    elements: list[Element],
    *,
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    outer_x: float,
    outer_y_start: float,
    outer_y_end: float,
    segments: int,
) -> np.ndarray:
    theta_values = np.linspace(float(theta_start), float(theta_end), 2 * int(segments) + 1)
    outer_y_values = np.linspace(float(outer_y_start), float(outer_y_end), len(theta_values))
    for j in range(0, len(theta_values) - 2, 2):
        local_theta = theta_values[j : j + 3]
        local_outer_y = outer_y_values[j : j + 3]
        inner = [
            add_node(center + radius * np.array([np.cos(theta), np.sin(theta)]))
            for theta in local_theta
        ]
        outer = [add_node((outer_x, y)) for y in local_outer_y]
        elements.append(
            Element(
                "T6",
                (inner[0], inner[1], inner[2], outer[0], outer[1], outer[2]),
                float(local_theta[-1] - local_theta[0]),
            )
        )
    return outer_y_values


def no_sweep_x_values(
    *,
    length: float,
    left_cut: float,
    left_inner: float,
    right_inner: float,
    right_cut: float,
    n_layers: int,
    x_divisions_multiplier: int,
) -> np.ndarray:
    target_h = 5.0 / n_layers
    values = [0.0]
    for a, b, minimum in (
        (0.0, left_cut, 1),
        (left_cut, left_inner, 1),
        (left_inner, right_inner, x_divisions_multiplier * n_layers),
        (right_inner, right_cut, 1),
        (right_cut, length, 1),
    ):
        divisions = max(minimum, int(round((b - a) / target_h)))
        segment = np.linspace(a, b, divisions + 1)
        values.extend(float(x) for x in segment[1:])
    return np.asarray(values, dtype=float)


def no_sweep_interval(start: float, end: float, divisions: int) -> np.ndarray:
    return np.linspace(float(start), float(end), int(divisions) + 1)


def divisions_for_size(length: float, target_h: float) -> int:
    return max(1, int(round(float(length) / float(target_h))))


def uniform_interval_by_size(start: float, end: float, target_h: float) -> np.ndarray:
    return no_sweep_interval(start, end, divisions_for_size(float(end) - float(start), target_h))


def cap_theta_values(
    center: np.ndarray,
    theta_start: float,
    theta_end: float,
    n_layers: int,
    bounds: tuple[float, float, float, float],
    cap_subdivisions_per_side: int,
    *,
    include_midpoints: bool = True,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    mid_direction = np.cos(0.5 * (theta_start + theta_end))
    if mid_direction < 0.0:
        key = [
            theta_start,
            np.arctan2(ymax - center[1], xmin - center[0]),
            np.pi,
            np.arctan2(ymin - center[1], xmin - center[0]) + 2.0 * np.pi,
            theta_end + 2.0 * np.pi if theta_end < theta_start else theta_end,
        ]
    else:
        key = [
            theta_start,
            np.arctan2(ymin - center[1], xmax - center[0]),
            0.0,
            np.arctan2(ymax - center[1], xmax - center[0]),
            theta_end,
        ]
    key = normalize_increasing_angles(key)

    values = [float(key[0])]
    for a0, a1 in zip(key[:-1], key[1:]):
        endpoints = np.linspace(a0, a1, cap_subdivisions_per_side + 1)
        for b0, b1 in zip(endpoints[:-1], endpoints[1:]):
            if include_midpoints:
                values.append(float(0.5 * (b0 + b1)))
            values.append(float(b1))
    return np.asarray(values, dtype=float)


def normalize_increasing_angles(values: list[float] | np.ndarray) -> np.ndarray:
    angles = np.asarray(values, dtype=float)
    for i in range(1, len(angles)):
        while angles[i] <= angles[i - 1]:
            angles[i] += 2.0 * np.pi
    return angles


def graded_interval(
    start: float,
    end: float,
    n_layers: int,
    radial_power: float,
    *,
    cluster: str,
) -> np.ndarray:
    eta = np.linspace(0.0, 1.0, n_layers + 1)
    if cluster == "start":
        values = start + (end - start) * eta**radial_power
    elif cluster == "end":
        values = end - (end - start) * (1.0 - eta) ** radial_power
    else:
        raise ValueError("cluster must be start or end")
    values[0] = start
    values[-1] = end
    return values


def ray_box_intersection(
    center: np.ndarray,
    theta: float,
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    direction = np.array([np.cos(theta), np.sin(theta)], dtype=float)
    candidates = []
    if abs(direction[0]) > 1.0e-12:
        for x in (xmin, xmax):
            t = (x - center[0]) / direction[0]
            y = center[1] + t * direction[1]
            if t > 1.0e-12 and ymin - 1.0e-10 <= y <= ymax + 1.0e-10:
                candidates.append((t, np.array([x, y], dtype=float)))
    if abs(direction[1]) > 1.0e-12:
        for y in (ymin, ymax):
            t = (y - center[1]) / direction[1]
            x = center[0] + t * direction[0]
            if t > 1.0e-12 and xmin - 1.0e-10 <= x <= xmax + 1.0e-10:
                candidates.append((t, np.array([x, y], dtype=float)))
    if not candidates:
        raise ValueError("ray does not intersect box")
    return min(candidates, key=lambda item: item[0])[1]


def add_rect_grid(
    add_node,
    elements: list[Element],
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> None:
    grid = np.empty((len(y_values), len(x_values)), dtype=int)
    for iy, y in enumerate(y_values):
        for ix, x in enumerate(x_values):
            grid[iy, ix] = add_node((float(x), float(y)))
    for iy in range(len(y_values) - 1):
        for ix in range(len(x_values) - 1):
            elements.append(
                Element(
                    "Q4",
                    (
                        int(grid[iy, ix]),
                        int(grid[iy, ix + 1]),
                        int(grid[iy + 1, ix + 1]),
                        int(grid[iy + 1, ix]),
                    ),
                )
            )


def solve_tool_jig(mesh: MixedMesh, material: PlaneStressMaterial) -> dict[str, float | int | str | np.ndarray]:
    K = assemble(mesh, material.D, float(mesh.metadata["thickness"]))
    loads = edge_loads(mesh)
    prescribed = {}
    for node, xy in enumerate(mesh.nodes):
        if np.isclose(xy[0], 0.0):
            prescribed[2 * node] = 0.0
            prescribed[2 * node + 1] = 0.0
    result = solve_dirichlet(K, loads, prescribed)
    vm = sample_von_mises(mesh, result.displacement, material)
    point_a = np.array([25.0, 9.0])
    a_id = int(np.argmin(np.linalg.norm(mesh.nodes - point_a, axis=1)))
    energy = 0.5 * float(result.displacement @ (K @ result.displacement))
    return {
        "mesh": str(mesh.metadata["mode"]),
        "nu": material.poisson_ratio,
        "N": int(mesh.metadata["N"]),
        "nodes": len(mesh.nodes),
        "dofs": 2 * len(mesh.nodes),
        "q4_elements": sum(1 for element in mesh.elements if element.kind == "Q4"),
        "transition4_elements": sum(1 for element in mesh.elements if element.kind == "T4"),
        "transition4c_elements": sum(1 for element in mesh.elements if element.kind == "T4C"),
        "transition5_elements": sum(1 for element in mesh.elements if element.kind == "T5"),
        "transition6_elements": sum(1 for element in mesh.elements if element.kind in {"T6", "T6C", "T6R"}),
        "transition6c_elements": sum(1 for element in mesh.elements if element.kind == "T6C"),
        "transition6r_elements": sum(1 for element in mesh.elements if element.kind == "T6R"),
        "cut_cell_elements": sum(1 for element in mesh.elements if element.kind.startswith("C")),
        "transition_elements": sum(1 for element in mesh.elements if element.kind in {"T4", "T4C", "T5", "T6", "T6C", "T6R"}),
        "u_A": float(result.displacement[2 * a_id]),
        "v_A": float(result.displacement[2 * a_id + 1]),
        "strain_energy": energy,
        "max_von_mises": float(np.max(vm)),
        "displacement": result.displacement,
    }


def assemble(mesh: MixedMesh, D: np.ndarray, thickness: float):
    K = lil_matrix((2 * len(mesh.nodes), 2 * len(mesh.nodes)), dtype=float)
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        if element.kind == "Q4":
            ke = q4_stiffness(coords, D, thickness)
        elif element.kind == "T4":
            ke = transition4_stiffness(coords, D, thickness)
        elif element.kind == "T4C":
            assert element.angle is not None
            ke = transition4c_stiffness(coords, D, element.angle, thickness)
        elif element.kind == "T5":
            assert element.angle is not None
            ke = transition5_stiffness(coords, D, element.angle, thickness)
        elif element.kind == "T6":
            assert element.angle is not None
            ke = transition6_stiffness(coords, D, element.angle, thickness)
        elif element.kind == "T6C":
            assert element.angle is not None
            ke = transition6c_stiffness(coords, D, element.angle, thickness)
        elif element.kind == "T6R":
            assert element.angle is not None and element.s_mid is not None
            ke = transition6r_stiffness(coords, D, element.angle, element.s_mid, thickness)
        elif element.kind.startswith("C"):
            ke = polygon_cut_cell_stiffness(coords, D, thickness)
        else:
            raise ValueError(f"unsupported element kind: {element.kind}")
        dofs = element_dofs(np.asarray(element.conn, dtype=int), 2)
        for a, ia in enumerate(dofs):
            for b, ib in enumerate(dofs):
                K[ia, ib] += ke[a, b]
    return K.tocsr()


def edge_loads(mesh: MixedMesh) -> np.ndarray:
    q = float(mesh.metadata["q"])
    thickness = float(mesh.metadata["thickness"])
    loads = np.zeros(2 * len(mesh.nodes), dtype=float)
    for n0, n1 in boundary_edges(mesh):
        p0 = mesh.nodes[n0]
        p1 = mesh.nodes[n1]
        length = float(np.linalg.norm(p1 - p0))
        if np.isclose(p0[1], 9.0) and np.isclose(p1[1], 9.0):
            loads[2 * n0 + 1] -= 0.5 * q * thickness * length
            loads[2 * n1 + 1] -= 0.5 * q * thickness * length
        if np.isclose(p0[0], 25.0) and np.isclose(p1[0], 25.0):
            loads[2 * n0] -= 0.5 * q * thickness * length
            loads[2 * n1] -= 0.5 * q * thickness * length
    return loads


def boundary_edges(mesh: MixedMesh) -> list[tuple[int, int]]:
    counts: dict[tuple[int, int], int] = {}
    for element in mesh.elements:
        if element.kind == "Q4":
            edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        elif element.kind == "T4":
            edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
        elif element.kind == "T4C":
            edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        elif element.kind == "T5":
            edges = [(0, 1), (1, 2), (2, 4), (4, 3), (3, 0)]
        elif element.kind in {"T6", "T6R"}:
            edges = [(0, 1), (1, 2), (2, 5), (5, 4), (4, 3), (3, 0)]
        elif element.kind == "T6C":
            edges = [(0, 1), (1, 2), (2, 5), (5, 3), (3, 4), (4, 0)]
        elif element.kind.startswith("C"):
            edges = [(i, (i + 1) % len(element.conn)) for i in range(len(element.conn))]
        else:
            raise ValueError(f"unsupported element kind: {element.kind}")
        conn = element.conn
        for a, b in edges:
            edge = tuple(sorted((conn[a], conn[b])))
            counts[edge] = counts.get(edge, 0) + 1
    return [edge for edge, count in counts.items() if count == 1]


def sample_von_mises(mesh: MixedMesh, displacement: np.ndarray, material: PlaneStressMaterial) -> np.ndarray:
    values = []
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        ue = displacement[element_dofs(np.asarray(element.conn, dtype=int), 2)]
        if element.kind == "Q4":
            for xi in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                for eta in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                    values.append(float(von_mises_plane_stress(material.D @ q4_strain(coords, ue, xi, eta))))
        elif element.kind == "T4":
            for xi in (0.25, 0.75):
                for s in (0.25, 0.75):
                    values.append(float(von_mises_plane_stress(material.D @ transition4_strain(coords, ue, xi, s))))
        elif element.kind == "T4C":
            assert element.angle is not None
            for xi in (0.25, 0.5, 0.75):
                for s in (0.2, 0.5, 0.8):
                    values.append(float(von_mises_plane_stress(material.D @ transition4c_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "T5":
            assert element.angle is not None
            for xi in (0.25, 0.5, 0.75):
                for s in (0.2, 0.5, 0.8):
                    values.append(float(von_mises_plane_stress(material.D @ transition5_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "T6":
            assert element.angle is not None
            for xi in (0.25, 0.5, 0.75):
                for s in (0.125, 0.375, 0.625, 0.875):
                    values.append(float(von_mises_plane_stress(material.D @ transition6_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "T6C":
            assert element.angle is not None
            for xi in (0.25, 0.5, 0.75):
                for s in (0.2, 0.5, 0.8):
                    values.append(float(von_mises_plane_stress(material.D @ transition6c_strain(coords, ue, element.angle, xi, s))))
        elif element.kind == "T6R":
            assert element.angle is not None and element.s_mid is not None
            samples = (0.5 * element.s_mid, element.s_mid, 0.5 * (1.0 + element.s_mid))
            for xi in (0.25, 0.5, 0.75):
                for s in samples:
                    values.append(float(von_mises_plane_stress(material.D @ transition6r_strain(coords, ue, element.angle, element.s_mid, xi, s))))
        elif element.kind.startswith("C"):
            for strain in polygon_cut_cell_sample_strains(coords, ue):
                values.append(float(von_mises_plane_stress(material.D @ strain)))
        else:
            raise ValueError(f"unsupported element kind: {element.kind}")
    return np.asarray(values, dtype=float)


def element_value(mesh: MixedMesh, element: Element, displacement: np.ndarray, material: PlaneStressMaterial) -> float:
    coords = mesh.nodes[list(element.conn)]
    ue = displacement[element_dofs(np.asarray(element.conn, dtype=int), 2)]
    if element.kind == "Q4":
        stress = material.D @ q4_strain(coords, ue, 0.0, 0.0)
    elif element.kind == "T4":
        stress = material.D @ transition4_strain(coords, ue, 0.5, 0.5)
    elif element.kind == "T4C":
        assert element.angle is not None
        stress = material.D @ transition4c_strain(coords, ue, element.angle, 0.5, 0.5)
    elif element.kind == "T5":
        assert element.angle is not None
        stress = material.D @ transition5_strain(coords, ue, element.angle, 0.5, 0.5)
    elif element.kind == "T6":
        assert element.angle is not None
        stress = material.D @ transition6_strain(coords, ue, element.angle, 0.5, 0.5)
    elif element.kind == "T6C":
        assert element.angle is not None
        stress = material.D @ transition6c_strain(coords, ue, element.angle, 0.5, 0.5)
    elif element.kind == "T6R":
        assert element.angle is not None and element.s_mid is not None
        stress = material.D @ transition6r_strain(coords, ue, element.angle, element.s_mid, 0.5, 0.5)
    elif element.kind.startswith("C"):
        strains = polygon_cut_cell_sample_strains(coords, ue)
        stress = material.D @ np.mean(strains, axis=0)
    else:
        raise ValueError(f"unsupported element kind: {element.kind}")
    return float(von_mises_plane_stress(stress))


def element_polygon(mesh: MixedMesh, element: Element) -> np.ndarray:
    coords = mesh.nodes[list(element.conn)]
    if element.kind == "Q4":
        return coords
    if element.kind == "T4":
        return np.asarray([coords[0], coords[1], coords[3], coords[2]])
    if element.kind == "T4C":
        inner = coords[:3]
        center = circle_center(inner)
        radius = float(np.mean(np.linalg.norm(inner - center, axis=1)))
        a0 = np.arctan2(inner[0, 1] - center[1], inner[0, 0] - center[0])
        a1 = np.arctan2(inner[2, 1] - center[1], inner[2, 0] - center[0])
        while a1 <= a0:
            a1 += 2.0 * np.pi
        theta = np.linspace(a0, a1, 24)
        arc = np.column_stack([center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta)])
        return np.vstack([arc, coords[3]])
    if element.kind == "T5":
        inner = coords[:3]
        outer = coords[3:]
        center = circle_center(inner)
        radius = float(np.mean(np.linalg.norm(inner - center, axis=1)))
        a0 = np.arctan2(inner[0, 1] - center[1], inner[0, 0] - center[0])
        a1 = np.arctan2(inner[2, 1] - center[1], inner[2, 0] - center[0])
        while a1 <= a0:
            a1 += 2.0 * np.pi
        theta = np.linspace(a0, a1, 24)
        arc = np.column_stack([center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta)])
        return np.vstack([arc, outer[1], outer[0]])
    if element.kind in {"T6", "T6R"}:
        inner = coords[:3]
        outer = coords[3:]
        center = circle_center(inner)
        radius = float(np.mean(np.linalg.norm(inner - center, axis=1)))
        a0 = np.arctan2(inner[0, 1] - center[1], inner[0, 0] - center[0])
        a1 = np.arctan2(inner[2, 1] - center[1], inner[2, 0] - center[0])
        while a1 <= a0:
            a1 += 2.0 * np.pi
        theta = np.linspace(a0, a1, 24)
        arc = np.column_stack([center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta)])
        return np.vstack([arc, outer[2], outer[1], outer[0]])
    if element.kind == "T6C":
        inner = coords[:3]
        center = circle_center(inner)
        radius = float(np.mean(np.linalg.norm(inner - center, axis=1)))
        a0 = np.arctan2(inner[0, 1] - center[1], inner[0, 0] - center[0])
        a1 = np.arctan2(inner[2, 1] - center[1], inner[2, 0] - center[0])
        while a1 <= a0:
            a1 += 2.0 * np.pi
        theta = np.linspace(a0, a1, 24)
        arc = np.column_stack([center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta)])
        return np.vstack([arc, coords[5], coords[3], coords[4]])
    if element.kind.startswith("C"):
        return coords
    raise ValueError(f"unsupported element kind: {element.kind}")


def circle_center(points: np.ndarray) -> np.ndarray:
    a, b, c = points
    matrix = np.array(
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
    return np.linalg.solve(matrix, rhs)


def draw_mesh_pair(q4_mesh: MixedMesh, hybrid_mesh: MixedMesh, stem: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), constrained_layout=True)
    for ax, mesh, title in zip(axes, [q4_mesh, hybrid_mesh], ["all-Q4", "Q4 + local C5-transition"]):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=10)
        for element in mesh.elements:
            poly = element_polygon(mesh, element)
            face = "#d9ecff" if element.kind in {"T4", "T5", "T6", "T6R"} else "#ffffff"
            edge = "#2b6cb0" if element.kind in {"T4", "T5", "T6", "T6R"} else "#555555"
            ax.add_patch(Polygon(poly, closed=True, facecolor=face, edgecolor=edge, linewidth=0.45))
        ax.set_xlim(-0.5, 25.5)
        ax.set_ylim(-0.5, 9.5)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_stress_pair(
    q4_mesh: MixedMesh,
    q4_u: np.ndarray,
    hybrid_mesh: MixedMesh,
    hybrid_u: np.ndarray,
    material: PlaneStressMaterial,
    stem: Path,
) -> None:
    values = [
        element_value(mesh, element, u, material)
        for mesh, u in [(q4_mesh, q4_u), (hybrid_mesh, hybrid_u)]
        for element in mesh.elements
    ]
    vmin = min(values)
    vmax = np.percentile(values, 96.0)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), constrained_layout=True)
    collection = None
    for ax, mesh, u, title in zip(axes, [q4_mesh, hybrid_mesh], [q4_u, hybrid_u], ["all-Q4", "Q4 + local C5-transition"]):
        patches = []
        colors = []
        for element in mesh.elements:
            patches.append(Polygon(element_polygon(mesh, element), closed=True))
            colors.append(element_value(mesh, element, u, material))
        collection = PatchCollection(patches, cmap="viridis", edgecolor="#333333", linewidth=0.2)
        collection.set_array(np.asarray(colors))
        collection.set_clim(vmin, vmax)
        ax.add_collection(collection)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-0.5, 25.5)
        ax.set_ylim(-0.5, 9.5)
    assert collection is not None
    cbar = fig.colorbar(collection, ax=axes, shrink=0.8)
    cbar.set_label("von Mises stress")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_csv(rows: list[dict[str, float | int | str | np.ndarray]], path: Path) -> None:
    keys = [key for key in rows[0] if key != "displacement"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in keys})


def write_latex(rows: list[dict[str, float | int | str | np.ndarray]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\hline",
        r"$\nu$ & Mesh & $N$ & DOF & C5 elems. & $u_A$ & $v_A$ & Energy \\",
        r"\hline",
    ]
    for row in rows:
        name = str(row["mesh"]).replace("_", r"\_")
        lines.append(
            f"{float(row['nu']):.1f} & {name} & {int(row['N'])} & {int(row['dofs'])} & "
            f"{int(row['transition5_elements'])} & {float(row['u_A']):.3e} & "
            f"{float(row['v_A']):.3e} & {float(row['strain_energy']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
