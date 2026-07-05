from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import gmsh
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"

RI = 0.0125
A = 0.03
LOWER = np.array([0.03, 0.03])
UPPER = np.array([0.03, 0.20])
RIGHT = np.array([0.20, 0.03])
FILLET = np.array([0.09, 0.09])
RF = 0.03


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    levels_by_boundary = {
        4: [("target 100 Q4", 1.3), ("target 150 Q4", 1.5), ("target 200 Q4", 2.0)],
        6: [("target 100 Q4", 1.1), ("target 150 Q4", 1.8), ("target 200 Q4", 2.0)],
    }
    boundary_counts = list(levels_by_boundary)
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 6.0), constrained_layout=True)
    rows = []
    for row, boundary_nodes in enumerate(boundary_counts):
        for col, (label, n) in enumerate(levels_by_boundary[boundary_nodes]):
            nodes, quads, other_count = build_chordal_q4_mesh(n, boundary_nodes)
            draw_mesh(axes[row, col], nodes, quads, n, label, boundary_nodes, other_count)
            rows.append(
                (
                    label,
                    n,
                    boundary_nodes,
                    len(nodes),
                    len(quads),
                    other_count,
                    circle_area_error_percent(boundary_nodes),
                )
            )

    stem = OUT / "strap_q4_coarse_boundary_node_variants"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    write_summary(stem.with_suffix(".csv"), rows)
    print(stem.with_suffix(".png"))


def build_chordal_q4_mesh(n: float, boundary_nodes: int) -> tuple[np.ndarray, np.ndarray, int]:
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(f"strap_q4_chordal_k{boundary_nodes}_n{n:g}")
        h = A / n
        point_tags: dict[tuple[float, float], int] = {}

        def p(x: float, y: float) -> int:
            key = (round(float(x), 12), round(float(y), 12))
            if key not in point_tags:
                point_tags[key] = gmsh.model.geo.addPoint(float(x), float(y), 0.0, h)
            return point_tags[key]

        def add_polyline(points: list[np.ndarray]) -> list[int]:
            tags = [p(pt[0], pt[1]) for pt in points]
            return [gmsh.model.geo.addLine(tags[i], tags[i + 1]) for i in range(len(tags) - 1)]

        semi_segments = max(2, boundary_nodes // 2)
        quarter_segments = max(1, int(math.ceil(semi_segments / 2.0)))

        outer_points: list[np.ndarray] = []
        outer_points.append(np.array([0.0, 0.0]))
        outer_points.append(np.array([RIGHT[0], 0.0]))
        outer_points.extend(arc_points(RIGHT, A, -0.5 * math.pi, 0.5 * math.pi, semi_segments)[1:])
        outer_points.append(np.array([FILLET[0], 2.0 * A]))
        outer_points.extend(arc_points(FILLET, RF, -0.5 * math.pi, -math.pi, quarter_segments)[1:])
        outer_points.append(np.array([2.0 * A, UPPER[1]]))
        outer_points.extend(arc_points(UPPER, A, 0.0, math.pi, semi_segments)[1:])
        outer_points.append(np.array([0.0, 0.0]))

        outer_curves = add_polyline(outer_points)
        outer_loop = gmsh.model.geo.addCurveLoop(outer_curves)
        hole_loops = [add_chordal_hole_loop(center, RI, boundary_nodes, p) for center in (LOWER, UPPER, RIGHT)]
        surface = gmsh.model.geo.addPlaneSurface([outer_loop, *hole_loops])
        gmsh.model.geo.synchronize()

        gmsh.model.mesh.setRecombine(2, surface)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h)
        gmsh.model.mesh.generate(2)

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        nodes_all = np.asarray(node_coords, dtype=float).reshape(-1, 3)[:, :2]
        tag_to_index = {int(tag): i for i, tag in enumerate(node_tags)}
        quads: list[list[int]] = []
        other_count = 0
        types, _, elem_node_tags = gmsh.model.mesh.getElements(2)
        for element_type, flat_nodes in zip(types, elem_node_tags):
            props = gmsh.model.mesh.getElementProperties(int(element_type))
            nodes_per_elem = int(props[3])
            data = np.asarray(flat_nodes, dtype=int).reshape(-1, nodes_per_elem)
            if nodes_per_elem == 4:
                for conn in data:
                    quads.append([tag_to_index[int(tag)] for tag in conn])
            else:
                other_count += len(data)
        used = sorted({node for quad in quads for node in quad})
        remap = {old: new for new, old in enumerate(used)}
        nodes = nodes_all[used]
        quad_array = np.asarray([[remap[node] for node in quad] for quad in quads], dtype=int)
        return nodes, quad_array, other_count
    finally:
        gmsh.finalize()


def arc_points(center: np.ndarray, radius: float, start: float, end: float, segments: int) -> list[np.ndarray]:
    return [
        center + radius * np.array([math.cos(theta), math.sin(theta)])
        for theta in np.linspace(start, end, segments + 1)
    ]


def add_chordal_hole_loop(center: np.ndarray, radius: float, boundary_nodes: int, add_point) -> int:
    angles = np.linspace(0.0, -2.0 * math.pi, boundary_nodes, endpoint=False)
    tags = [add_point(center[0] + radius * math.cos(theta), center[1] + radius * math.sin(theta)) for theta in angles]
    lines = [gmsh.model.geo.addLine(tags[i], tags[(i + 1) % boundary_nodes]) for i in range(boundary_nodes)]
    return gmsh.model.geo.addCurveLoop(lines)


def draw_mesh(
    ax,
    nodes: np.ndarray,
    quads: np.ndarray,
    n: float,
    label: str,
    boundary_nodes: int,
    other_count: int,
) -> None:
    edge_counter: Counter[tuple[int, int]] = Counter()
    for quad in quads:
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            edge_counter[tuple(sorted((int(quad[a]), int(quad[b]))))] += 1
    inner_edges = [edge for edge, count in edge_counter.items() if count == 2]
    boundary_edges = [edge for edge, count in edge_counter.items() if count == 1]
    ax.add_collection(LineCollection([nodes[list(edge)] for edge in inner_edges], colors="#aaaaaa", linewidths=0.34))
    ax.add_collection(LineCollection([nodes[list(edge)] for edge in boundary_edges], colors="#2f6fb7", linewidths=0.72))
    draw_exact_boundaries(ax)
    ax.set_aspect("equal")
    ax.set_xlim(-0.006, 0.235)
    ax.set_ylim(-0.006, 0.235)
    ax.axis("off")
    area_err = circle_area_error_percent(boundary_nodes)
    title = (
        f"{label}, {boundary_nodes}-node circular boundary\n"
        f"{len(quads):,} Q4, area error {area_err:.1f}%"
    )
    if other_count:
        title += f", other={other_count}"
    ax.set_title(title, fontsize=8)


def draw_exact_boundaries(ax) -> None:
    theta = np.linspace(0.0, 2.0 * math.pi, 240)
    for center in (LOWER, UPPER, RIGHT):
        xy = center + RI * np.column_stack([np.cos(theta), np.sin(theta)])
        ax.plot(xy[:, 0], xy[:, 1], color="black", linewidth=0.72, linestyle=(0, (4, 2)), zorder=5)
    theta = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 140)
    xy = RIGHT + A * np.column_stack([np.cos(theta), np.sin(theta)])
    ax.plot(xy[:, 0], xy[:, 1], color="black", linewidth=0.72, linestyle=(0, (4, 2)), zorder=5)
    theta = np.linspace(0.0, math.pi, 140)
    xy = UPPER + A * np.column_stack([np.cos(theta), np.sin(theta)])
    ax.plot(xy[:, 0], xy[:, 1], color="black", linewidth=0.72, linestyle=(0, (4, 2)), zorder=5)
    theta = np.linspace(math.pi, 1.5 * math.pi, 120)
    xy = FILLET + RF * np.column_stack([np.cos(theta), np.sin(theta)])
    ax.plot(xy[:, 0], xy[:, 1], color="black", linewidth=0.72, linestyle=(0, (4, 2)), zorder=5)


def circle_area_error_percent(boundary_nodes: int) -> float:
    polygon_area_ratio = boundary_nodes * math.sin(2.0 * math.pi / boundary_nodes) / (2.0 * math.pi)
    return 100.0 * (1.0 - polygon_area_ratio)


def write_summary(path: Path, rows: list[tuple]) -> None:
    lines = ["label,N,boundary_nodes,nodes,q4_elements,other_elements,circle_area_error_percent"]
    for row in rows:
        lines.append(",".join(str(value) for value in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
