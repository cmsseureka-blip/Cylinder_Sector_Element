from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import triangle as tr
from matplotlib.collections import LineCollection
from matplotlib.ticker import NullFormatter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from export_strap_full_n2_model import A, LOWER, RI, RIGHT, UPPER, MeshBuilder, build_full_strap  # noqa: E402
from plate_element.material import PlaneStressMaterial  # noqa: E402
from run_reference_strap_plate_comparison import Element, Mesh, solve_strap_case  # noqa: E402

OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"
INPUTS = ROOT / "inputs"
EVAL_LEVELS = (2, 4, 8)

CENTERS = {
    "lower_fixed": LOWER,
    "upper_fixed": UPPER,
    "right_loaded": RIGHT,
}


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    INPUTS.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.30)

    rows = []
    for n in args.eval_levels:
        for mode in ("swept", "hybrid"):
            mesh_builder = build_full_strap(mode, n)
            row = solve_mesh(builder_to_solver_mesh(mesh_builder, mode, n), material, mode, n)
            rows.append(row)
            print(compact(row), flush=True)

    tri_nodes, tri_elements, boundary_node_sets = build_tri_reference(
        target_dofs=args.target_dofs,
        boundary_segments=args.boundary_segments,
        quality_angle=args.quality_angle,
    )
    audit = audit_tri_mesh(tri_nodes, tri_elements, boundary_node_sets)
    write_audit(audit, args.target_dofs)
    print({key: audit[key] for key in audit if key != "examples"}, flush=True)
    if audit["status"] != "PASS":
        raise RuntimeError(f"triangle reference connectivity audit failed: {audit}")

    write_tri_reference_deck(tri_nodes, tri_elements, args.target_dofs)
    draw_tri_reference_mesh(tri_nodes, tri_elements, args.target_dofs)
    tri_mesh = tri_to_solver_mesh(tri_nodes, tri_elements, boundary_node_sets, args.target_dofs)
    reference_row = solve_mesh(tri_mesh, material, "tri_reference", args.target_dofs, is_reference=True)
    print(compact(reference_row), flush=True)

    add_reference_errors(rows, reference_row)
    all_rows = rows + [reference_row]
    stem = OUT / f"strap_full_n{'_n'.join(str(n) for n in args.eval_levels)}_triref{args.target_dofs}_performance"
    write_csv(all_rows, stem.with_suffix(".csv"))
    write_latex(all_rows, stem.with_name(stem.name + "_table.tex"))
    draw_performance(rows, reference_row, stem)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare strap meshes against a large constrained triangular reference mesh.")
    parser.add_argument("--target-dofs", type=int, default=220000, help="Approximate target displacement DOFs for the triangle reference.")
    parser.add_argument("--boundary-segments", type=int, default=512, help="Full-circle segment count used for circular boundaries.")
    parser.add_argument("--quality-angle", type=float, default=25.0, help="Triangle minimum angle quality option.")
    parser.add_argument("--eval-levels", nargs="+", type=int, default=list(EVAL_LEVELS), help="Levels to compare.")
    return parser.parse_args()


def build_tri_reference(
    *,
    target_dofs: int,
    boundary_segments: int,
    quality_angle: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, set[int]]]:
    pslg, boundary_marker_to_label = make_pslg(boundary_segments)
    area = strap_area_estimate()
    max_area = area / max(1, int(target_dofs))
    options = f"pq{quality_angle:g}a{max_area:.12f}"
    result = tr.triangulate(pslg, options)
    nodes = np.asarray(result["vertices"], dtype=float)
    triangles = np.asarray(result["triangles"], dtype=int)
    if triangles.min() < 0:
        raise ValueError("triangle returned a negative node index")
    triangles = orient_triangles_ccw(nodes, triangles)
    boundary_node_sets = recover_boundary_node_sets(result, boundary_marker_to_label)
    return nodes, triangles, boundary_node_sets


def make_pslg(boundary_segments: int) -> tuple[dict[str, np.ndarray], dict[int, str]]:
    points: list[tuple[float, float]] = []
    segments: list[tuple[int, int]] = []
    markers: list[int] = []
    marker_to_label = {1: "outer", 2: "lower_fixed", 3: "upper_fixed", 4: "right_loaded"}

    def add_point(point: tuple[float, float]) -> int:
        points.append((float(point[0]), float(point[1])))
        return len(points) - 1

    def add_loop(loop: list[tuple[float, float]], marker: int) -> None:
        ids = [add_point(point) for point in loop]
        for a, b in zip(ids, ids[1:] + ids[:1]):
            segments.append((a, b))
            markers.append(marker)

    add_loop(outer_boundary_points(max(24, boundary_segments // 2)), 1)
    for marker, center in ((2, LOWER), (3, UPPER), (4, RIGHT)):
        add_loop(circle_points(center, RI, boundary_segments, clockwise=True), marker)

    return (
        {
            "vertices": np.asarray(points, dtype=float),
            "segments": np.asarray(segments, dtype=int),
            "segment_markers": np.asarray(markers, dtype=int).reshape(-1, 1),
            "holes": np.asarray([LOWER, UPPER, RIGHT], dtype=float),
        },
        marker_to_label,
    )


def outer_boundary_points(cap_segments: int) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    points.append((0.0, 0.0))
    points.append((RIGHT[0], 0.0))
    for theta in np.linspace(-0.5 * math.pi, 0.5 * math.pi, cap_segments + 1)[1:]:
        points.append(tuple(RIGHT + A * np.asarray([math.cos(theta), math.sin(theta)])))
    points.append((0.06, 0.06))
    points.append((0.06, UPPER[1]))
    for theta in np.linspace(0.0, math.pi, cap_segments + 1)[1:]:
        points.append(tuple(UPPER + A * np.asarray([math.cos(theta), math.sin(theta)])))
    return dedupe_consecutive(points)


def circle_points(center: np.ndarray, radius: float, count: int, *, clockwise: bool) -> list[tuple[float, float]]:
    theta = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    if clockwise:
        theta = theta[::-1]
    return [tuple(center + radius * np.asarray([math.cos(t), math.sin(t)])) for t in theta]


def dedupe_consecutive(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for point in points:
        if not out or np.linalg.norm(np.asarray(point) - np.asarray(out[-1])) > 1.0e-13:
            out.append(point)
    if len(out) > 1 and np.linalg.norm(np.asarray(out[0]) - np.asarray(out[-1])) <= 1.0e-13:
        out.pop()
    return out


def recover_boundary_node_sets(result: dict[str, np.ndarray], marker_to_label: dict[int, str]) -> dict[str, set[int]]:
    boundary_node_sets = {label: set() for label in marker_to_label.values()}
    segments = np.asarray(result.get("segments", []), dtype=int)
    markers = np.asarray(result.get("segment_markers", []), dtype=int).reshape(-1)
    for segment, marker in zip(segments, markers):
        label = marker_to_label.get(int(marker))
        if label is None:
            continue
        boundary_node_sets[label].update(int(node) for node in segment)
    return boundary_node_sets


def orient_triangles_ccw(nodes: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    oriented = np.array(triangles, dtype=int, copy=True)
    xy = nodes[oriented]
    signed = 0.5 * (
        xy[:, 0, 0] * (xy[:, 1, 1] - xy[:, 2, 1])
        + xy[:, 1, 0] * (xy[:, 2, 1] - xy[:, 0, 1])
        + xy[:, 2, 0] * (xy[:, 0, 1] - xy[:, 1, 1])
    )
    flip = signed < 0.0
    oriented[flip, 1], oriented[flip, 2] = oriented[flip, 2], oriented[flip, 1].copy()
    return oriented


def tri_to_solver_mesh(
    nodes: np.ndarray,
    triangles: np.ndarray,
    boundary_node_sets: dict[str, set[int]],
    target_dofs: int,
) -> Mesh:
    hole_nodes = {}
    for label, center in CENTERS.items():
        ids = np.asarray(sorted(boundary_node_sets[label]), dtype=int)
        angles = np.unwrap(np.arctan2(nodes[ids, 1] - center[1], nodes[ids, 0] - center[0]))
        hole_nodes[label] = tuple(int(ids[index]) for index in np.argsort(angles))
    elements = tuple(Element("TRI3", tuple(int(node) for node in tri)) for tri in triangles)
    return Mesh(
        nodes=nodes,
        elements=elements,
        hole_nodes=hole_nodes,
        metadata={
            "mode": "tri_reference",
            "N": target_dofs,
            "hole_radius": RI,
            "arm_half_width": A,
            "inner_fillet_radius": 0.0,
            "q4_target_h": 0.0,
            "vertical_q4_columns": 0,
            "horizontal_q4_rows": 0,
            "q": 10.0,
            "thickness": 0.01,
        },
    )


def builder_to_solver_mesh(mesh_builder: MeshBuilder, mode: str, n: int) -> Mesh:
    nodes = np.asarray(mesh_builder.nodes, dtype=float)
    elements = tuple(solver_element(kind, conn, nodes) for kind, conn in mesh_builder.elements)
    solver_mode = "hybrid" if mode == "hybrid" else "swept_q4"
    return Mesh(
        nodes=nodes,
        elements=elements,
        hole_nodes=collect_hole_nodes(nodes),
        metadata={
            "mode": solver_mode,
            "N": n,
            "hole_radius": RI,
            "arm_half_width": A,
            "inner_fillet_radius": 0.0,
            "q4_target_h": 0.03 / n,
            "vertical_q4_columns": 0,
            "horizontal_q4_rows": 0,
            "q": 10.0,
            "thickness": 0.01,
        },
    )


def solver_element(kind: str, conn: tuple[int, ...], nodes: np.ndarray) -> Element:
    zero_based = tuple(node - 1 for node in conn)
    if kind == "AS6":
        return Element(kind, zero_based, center=tuple(infer_as6_center(nodes[list(zero_based)])))
    return Element(kind, zero_based)


def infer_as6_center(coords: np.ndarray) -> np.ndarray:
    inner = coords[[0, 2, 4]]
    outer = coords[[1, 3, 5]]
    return np.asarray(
        min(
            (UPPER, RIGHT),
            key=lambda center: float(
                np.mean(np.abs(np.linalg.norm(inner - center, axis=1) - RI))
                + np.mean(np.abs(np.linalg.norm(outer - center, axis=1) - 0.5 * A))
            ),
        ),
        dtype=float,
    )


def collect_hole_nodes(nodes: np.ndarray) -> dict[str, tuple[int, ...]]:
    result = {}
    for label, center in CENTERS.items():
        distances = np.linalg.norm(nodes - center, axis=1)
        ids = np.where(np.abs(distances - RI) <= 1.0e-8)[0]
        if len(ids) < 4:
            raise ValueError(f"{label}: expected at least four boundary nodes, got {len(ids)}")
        angles = np.unwrap(np.arctan2(nodes[ids, 1] - center[1], nodes[ids, 0] - center[0]))
        result[label] = tuple(int(ids[index]) for index in np.argsort(angles))
    return result


def solve_mesh(
    mesh: Mesh,
    material: PlaneStressMaterial,
    mode: str,
    n: int,
    *,
    is_reference: bool = False,
) -> dict[str, float | int | str]:
    start = time.perf_counter()
    result = solve_strap_case(mesh, material)
    elapsed = time.perf_counter() - start
    displacement = np.asarray(result["displacement"], dtype=float)
    loaded = np.asarray(mesh.hole_nodes["right_loaded"], dtype=int)
    mean_uy = float(np.mean(displacement[2 * loaded + 1]))
    return {
        "mesh": mesh.metadata["mode"],
        "label": {"hybrid": "Q4 + C5/AS6", "swept": "swept Q4", "tri_reference": "TRI3 reference"}.get(mode, str(mode)),
        "N": n,
        "nodes": len(mesh.nodes),
        "dofs": 2 * len(mesh.nodes),
        "elements": len(mesh.elements),
        "q4_elements": sum(1 for element in mesh.elements if element.kind == "Q4"),
        "c5_elements": sum(1 for element in mesh.elements if element.kind == "C5"),
        "as6_elements": sum(1 for element in mesh.elements if element.kind == "AS6"),
        "tri3_elements": sum(1 for element in mesh.elements if element.kind == "TRI3"),
        "solve_time_s": elapsed,
        "strain_energy": float(result["strain_energy"]),
        "loaded_hole_mean_uy": mean_uy,
        "reaction": float(result["total_vertical_reaction"]),
        "reference_load": float(result["total_reference_load"]),
        "reaction_error": abs(float(result["total_vertical_reaction"]) - float(result["total_reference_load"]))
        / abs(float(result["total_reference_load"])),
        "hole_boundary_error": float(result["hole_boundary_error"]),
        "hole_area_error": float(result["hole_area_error"]),
        "max_von_mises": float(result["max_von_mises"]),
        "max_loaded_hole_von_mises": float(result["max_loaded_hole_von_mises"]),
        "is_reference": int(is_reference),
    }


def audit_tri_mesh(nodes: np.ndarray, triangles: np.ndarray, boundary_node_sets: dict[str, set[int]]) -> dict[str, object]:
    node_count = len(nodes)
    elem_count = len(triangles)
    referenced = triangles.reshape(-1)
    missing_refs = int(np.sum((referenced < 0) | (referenced >= node_count)))
    repeated = int(sum(1 for tri in triangles if len(set(int(node) for node in tri)) != 3))
    duplicate_coordinates = node_count - len({(round(float(x), 12), round(float(y), 12)) for x, y in nodes})
    areas = triangle_areas(nodes, triangles)
    non_positive_area = int(np.sum(areas <= 1.0e-16))
    edge_counter: Counter[tuple[int, int]] = Counter()
    for tri in triangles:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edge_counter[tuple(sorted((int(tri[a]), int(tri[b]))))] += 1
    over_connected = sum(1 for count in edge_counter.values() if count > 2)
    free_edges = [edge for edge, count in edge_counter.items() if count == 1]
    free_edge_count = len(free_edges)
    hanging = count_hanging_nodes_fast(nodes, list(edge_counter))
    boundary_counts = {label: len(boundary_node_sets.get(label, set())) for label in ("outer", "lower_fixed", "upper_fixed", "right_loaded")}
    boundary_radius_error = {
        label: max_radius_error(nodes, boundary_node_sets[label], center)
        for label, center in CENTERS.items()
    }
    expected_free_edges = sum(boundary_counts.values())
    boundary_radius_limit = 2.0e-6
    status = (
        "PASS"
        if missing_refs == 0
        and repeated == 0
        and duplicate_coordinates == 0
        and non_positive_area == 0
        and over_connected == 0
        and hanging == 0
        and free_edge_count == expected_free_edges
        and all(value <= boundary_radius_limit for value in boundary_radius_error.values())
        else "CHECK"
    )
    return {
        "status": status,
        "nodes": node_count,
        "dofs": 2 * node_count,
        "elements": elem_count,
        "missing_refs": missing_refs,
        "repeated_nodes": repeated,
        "duplicate_coordinates": duplicate_coordinates,
        "non_positive_area": non_positive_area,
        "over_connected_edges": over_connected,
        "free_edges": free_edge_count,
        "expected_free_edges": expected_free_edges,
        "hanging_edges": hanging,
        "min_area": float(np.min(areas)),
        "max_area": float(np.max(areas)),
        "boundary_counts": boundary_counts,
        "boundary_radius_error": boundary_radius_error,
        "boundary_radius_limit": boundary_radius_limit,
    }


def triangle_areas(nodes: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    xy = nodes[triangles]
    return 0.5 * (
        xy[:, 0, 0] * (xy[:, 1, 1] - xy[:, 2, 1])
        + xy[:, 1, 0] * (xy[:, 2, 1] - xy[:, 0, 1])
        + xy[:, 2, 0] * (xy[:, 0, 1] - xy[:, 1, 1])
    )


def count_hanging_nodes_fast(nodes: np.ndarray, edges: list[tuple[int, int]]) -> int:
    tree = cKDTree(nodes)
    hanging = 0
    for a, b in edges:
        p = nodes[a]
        q = nodes[b]
        v = q - p
        length = float(np.linalg.norm(v))
        if length <= 1.0e-14:
            continue
        center = 0.5 * (p + q)
        for idx in tree.query_ball_point(center, 0.5 * length + 1.0e-11):
            if idx in (a, b):
                continue
            r = nodes[idx]
            cross = abs(float(v[0] * (r[1] - p[1]) - v[1] * (r[0] - p[0]))) / length
            dot = float(np.dot(r - p, v))
            if cross <= 1.0e-10 and 1.0e-10 < dot < length * length - 1.0e-10:
                hanging += 1
                break
    return hanging


def max_radius_error(nodes: np.ndarray, node_ids: set[int], center: np.ndarray) -> float:
    ids = np.asarray(sorted(node_ids), dtype=int)
    return float(np.max(np.abs(np.linalg.norm(nodes[ids] - center, axis=1) - RI)))


def write_audit(audit: dict[str, object], target_dofs: int) -> None:
    path = OUT / f"strap_tri_reference_{target_dofs}_connectivity_audit.txt"
    lines = [f"{key} = {value}" for key, value in audit.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tri_reference_deck(nodes: np.ndarray, triangles: np.ndarray, target_dofs: int) -> None:
    path = INPUTS / f"strap_tri_reference_{target_dofs}_node_connectivity.txt"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"# mesh = strap_tri_reference_{target_dofs}\n")
        handle.write("# node_id and element connectivity are 1-based.\n")
        handle.write("[meta]\n")
        handle.write(f"target_dofs = {target_dofs}\n")
        handle.write(f"hole_radius = {RI:.12g}\n")
        handle.write(f"arm_half_width = {A:.12g}\n")
        handle.write(f"node_count = {len(nodes)}\n")
        handle.write(f"element_count = {len(triangles)}\n")
        handle.write(f"TRI3_elements = {len(triangles)}\n\n")
        handle.write("[nodes]\n# node_id, x, y\n")
        for node_id, (x, y) in enumerate(nodes, start=1):
            handle.write(f"{node_id}, {x:.12g}, {y:.12g}\n")
        handle.write("\n[elements]\n# element_id, kind, node_ids\n")
        for element_id, tri in enumerate(triangles, start=1):
            handle.write(f"{element_id}, TRI3, {' '.join(str(int(node) + 1) for node in tri)}\n")


def draw_tri_reference_mesh(nodes: np.ndarray, triangles: np.ndarray, target_dofs: int) -> None:
    segments = tri_segments(nodes, triangles)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
    for ax, title, xlim, ylim, line_width in (
        (axes[0], f"TRI3 reference, target DOF={target_dofs}", (-0.012, 0.235), (-0.012, 0.235), 0.06),
        (axes[1], "right loaded hole zoom", (0.155, 0.235), (-0.015, 0.075), 0.18),
    ):
        ax.add_collection(LineCollection(segments, colors="#8d8d8d", linewidths=line_width))
        draw_reference_boundaries(ax)
        ax.set_title(f"{title}\n{len(nodes)} nodes, {len(triangles)} elems", fontsize=9)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    stem = OUT / f"strap_tri_reference_{target_dofs}_mesh"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def tri_segments(nodes: np.ndarray, triangles: np.ndarray) -> list[np.ndarray]:
    edges: set[tuple[int, int]] = set()
    for tri in triangles:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges.add(tuple(sorted((int(tri[a]), int(tri[b])))))
    return [nodes[list(edge)] for edge in sorted(edges)]


def draw_reference_boundaries(ax) -> None:
    theta_full = np.linspace(0.0, 2.0 * math.pi, 360)
    for center in (LOWER, UPPER, RIGHT):
        ax.plot(center[0] + RI * np.cos(theta_full), center[1] + RI * np.sin(theta_full), color="black", linewidth=0.65)
    theta_top = np.linspace(0.0, math.pi, 220)
    ax.plot(UPPER[0] + A * np.cos(theta_top), UPPER[1] + A * np.sin(theta_top), color="black", linewidth=0.65)
    theta_right = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 220)
    ax.plot(RIGHT[0] + A * np.cos(theta_right), RIGHT[1] + A * np.sin(theta_right), color="black", linewidth=0.65)


def add_reference_errors(rows: list[dict[str, float | int | str]], reference: dict[str, float | int | str]) -> None:
    ref_energy = float(reference["strain_energy"])
    ref_uy = float(reference["loaded_hole_mean_uy"])
    ref_vm = float(reference["max_loaded_hole_von_mises"])
    for row in rows:
        row["err_energy_ref"] = abs(float(row["strain_energy"]) - ref_energy) / abs(ref_energy)
        row["err_loaded_hole_uy_ref"] = abs(float(row["loaded_hole_mean_uy"]) - ref_uy) / abs(ref_uy)
        row["err_loaded_hole_vm_ref"] = abs(float(row["max_loaded_hole_von_mises"]) - ref_vm) / abs(ref_vm)
    reference["err_energy_ref"] = 0.0
    reference["err_loaded_hole_uy_ref"] = 0.0
    reference["err_loaded_hole_vm_ref"] = 0.0


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{llrrrrrrrr}",
        r"\hline",
        r"Mesh & $N$ & DOF & Q4 & C5 & AS6 & $U$ & $e_U$ & $\bar{u}_y$ & $e_{\bar{u}}$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['label']} & {int(row['N'])} & {int(row['dofs'])} & "
            f"{int(row['q4_elements'])} & {int(row['c5_elements'])} & {int(row['as6_elements'])} & "
            f"{float(row['strain_energy']):.3e} & {float(row['err_energy_ref']):.3e} & "
            f"{float(row['loaded_hole_mean_uy']):.3e} & {float(row['err_loaded_hole_uy_ref']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def draw_performance(rows: list[dict[str, float | int | str]], reference: dict[str, float | int | str], stem: Path) -> None:
    styles = {
        "swept_q4": {"label": "swept Q4", "color": "#2563eb", "marker": "o"},
        "hybrid": {"label": "Q4 + C5/AS6", "color": "#c2410c", "marker": "s"},
    }
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), constrained_layout=True)
    for mesh_key, style in styles.items():
        selected = sorted([row for row in rows if row["mesh"] == mesh_key], key=lambda row: int(row["N"]))
        dof = np.asarray([float(row["dofs"]) for row in selected])
        energy_error = np.asarray([max(float(row["err_energy_ref"]), 1.0e-16) for row in selected])
        displacement_error = np.asarray([max(float(row["err_loaded_hole_uy_ref"]), 1.0e-16) for row in selected])
        solve_time = np.asarray([float(row["solve_time_s"]) for row in selected])
        axes[0].loglog(dof, energy_error, marker=style["marker"], color=style["color"], label=style["label"])
        axes[1].loglog(dof, displacement_error, marker=style["marker"], color=style["color"], label=style["label"])
        axes[2].plot(dof, solve_time, marker=style["marker"], color=style["color"], label=style["label"])
    axes[2].scatter(
        [float(reference["dofs"])],
        [float(reference["solve_time_s"])],
        marker="*",
        s=110,
        color="#111827",
        label=f"TRI3 reference ({int(reference['dofs'])} DOF)",
        zorder=4,
    )
    axes[0].set_ylabel("relative strain-energy error")
    axes[1].set_ylabel("relative loaded-hole displacement error")
    axes[2].set_ylabel("wall time (s)")
    for ax in axes:
        ax.set_xlabel("DOF")
        ax.grid(True, which="both", color="#d8d8d8", linewidth=0.5)
    axes[2].set_xscale("log")
    for ax in axes[:2]:
        ax.set_xticks([100, 300, 1000])
        ax.set_xticklabels(["100", "300", "1000"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", labelsize=8)
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def strap_area_estimate() -> float:
    outer = 0.06 * 0.20 + 0.20 * 0.06 - 0.06 * 0.06 + math.pi * A * A
    holes = 3.0 * math.pi * RI * RI
    return outer - holes


def compact(row: dict[str, float | int | str]) -> dict[str, float | int | str]:
    return {
        "mesh": row["mesh"],
        "N": row["N"],
        "dofs": row["dofs"],
        "elements": row["elements"],
        "time": row["solve_time_s"],
        "U": row["strain_energy"],
        "uy": row["loaded_hole_mean_uy"],
        "reaction_error": row["reaction_error"],
        "is_reference": row["is_reference"],
    }


if __name__ == "__main__":
    main()
