from __future__ import annotations

import math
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
    levels = [
        ("Ultra coarse", 1),
        ("Very coarse", 2),
        ("Coarse", 4),
        ("Medium", 6),
        ("Fine", 9),
        ("Very fine", 23),
        ("Reference", 50),
    ]
    fig = plt.figure(figsize=(8.6, 8.4), constrained_layout=True)
    subfigs = fig.subfigures(3, 1, height_ratios=[1.0, 1.0, 0.78])
    top_axes = subfigs[0].subplots(1, 3)
    middle_axes = subfigs[1].subplots(1, 3)
    bottom_axes = subfigs[2].subplots(1, 3)
    axes = [*top_axes, *middle_axes, bottom_axes[1]]
    summaries = []
    for ax, (label, n) in zip(axes, levels):
        nodes, quads, other_count = build_gmsh_q4_mesh(n)
        draw_mesh(ax, nodes, quads, n, label, other_count)
        summaries.append((label, n, len(nodes), len(quads), other_count))
    bottom_axes[0].axis("off")
    bottom_axes[2].axis("off")
    stem = OUT / "strap_q4_only_gmsh_sweep_mesh_levels"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    write_summary(stem.with_suffix(".csv"), summaries)
    print(stem.with_suffix(".png"))


def build_gmsh_q4_mesh(n: float, *, force_all_quads: bool = True) -> tuple[np.ndarray, np.ndarray, int]:
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(f"strap_q4_only_n{n:g}")
    h = A / n
    point_tags: dict[tuple[float, float], int] = {}

    def p(x: float, y: float) -> int:
        key = (round(float(x), 12), round(float(y), 12))
        if key not in point_tags:
            point_tags[key] = gmsh.model.geo.addPoint(float(x), float(y), 0.0, h)
        return point_tags[key]

    def arc_points(center: np.ndarray, radius: float, angles: list[float]) -> list[int]:
        return [p(center[0] + radius * math.cos(theta), center[1] + radius * math.sin(theta)) for theta in angles]

    c_right = p(*RIGHT)
    c_upper = p(*UPPER)
    c_fillet = p(*FILLET)

    p0 = p(0.0, 0.0)
    p1 = p(RIGHT[0], 0.0)
    pr = p(RIGHT[0] + A, RIGHT[1])
    p3 = p(RIGHT[0], 2.0 * A)
    p4 = p(FILLET[0], 2.0 * A)
    pfm = p(FILLET[0] - RF / math.sqrt(2.0), FILLET[1] - RF / math.sqrt(2.0))
    p5 = p(2.0 * A, FILLET[1])
    p6 = p(2.0 * A, UPPER[1])
    pu = p(UPPER[0], UPPER[1] + A)
    p8 = p(0.0, UPPER[1])

    curves = [
        gmsh.model.geo.addLine(p0, p1),
        gmsh.model.geo.addCircleArc(p1, c_right, pr),
        gmsh.model.geo.addCircleArc(pr, c_right, p3),
        gmsh.model.geo.addLine(p3, p4),
        gmsh.model.geo.addCircleArc(p4, c_fillet, pfm),
        gmsh.model.geo.addCircleArc(pfm, c_fillet, p5),
        gmsh.model.geo.addLine(p5, p6),
        gmsh.model.geo.addCircleArc(p6, c_upper, pu),
        gmsh.model.geo.addCircleArc(pu, c_upper, p8),
        gmsh.model.geo.addLine(p8, p0),
    ]
    outer_loop = gmsh.model.geo.addCurveLoop(curves)
    hole_loops = [add_circle_loop(center, RI, h, p) for center in (LOWER, UPPER, RIGHT)]
    surface = gmsh.model.geo.addPlaneSurface([outer_loop, *hole_loops])
    gmsh.model.geo.synchronize()

    gmsh.model.mesh.setRecombine(2, surface)
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)
    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1 if force_all_quads else 0)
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
    gmsh.finalize()
    return nodes, quad_array, other_count


def add_circle_loop(center: np.ndarray, radius: float, h: float, add_point) -> int:
    c = add_point(center[0], center[1])
    pts = [
        add_point(center[0] + radius, center[1]),
        add_point(center[0], center[1] + radius),
        add_point(center[0] - radius, center[1]),
        add_point(center[0], center[1] - radius),
    ]
    arcs = [
        gmsh.model.geo.addCircleArc(pts[0], c, pts[1]),
        gmsh.model.geo.addCircleArc(pts[1], c, pts[2]),
        gmsh.model.geo.addCircleArc(pts[2], c, pts[3]),
        gmsh.model.geo.addCircleArc(pts[3], c, pts[0]),
    ]
    return gmsh.model.geo.addCurveLoop(arcs)


def draw_mesh(ax, nodes: np.ndarray, quads: np.ndarray, n: int, label: str, other_count: int) -> None:
    edges = set()
    for quad in quads:
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            edges.add(tuple(sorted((int(quad[a]), int(quad[b])))))
    segments = [nodes[list(edge)] for edge in sorted(edges)]
    linewidth = 0.34 if n <= 9 else 0.12
    ax.add_collection(LineCollection(segments, colors="#8a8a8a", linewidths=linewidth))
    draw_exact_boundaries(ax, 0.80 if n <= 9 else 0.45)
    ax.set_aspect("equal")
    ax.set_xlim(-0.006, 0.235)
    ax.set_ylim(-0.006, 0.235)
    ax.axis("off")
    title = f"{label} Q4-only (N={n})\n{len(quads):,} Q4"
    if other_count:
        title += f", other={other_count}"
    ax.set_title(title, fontsize=8)


def draw_exact_boundaries(ax, linewidth: float) -> None:
    theta = np.linspace(0.0, 2.0 * math.pi, 240)
    for center in (LOWER, UPPER, RIGHT):
        xy = center + RI * np.column_stack([np.cos(theta), np.sin(theta)])
        ax.fill(xy[:, 0], xy[:, 1], color="white", zorder=5)
        ax.plot(xy[:, 0], xy[:, 1], color="black", linewidth=linewidth, zorder=6)
    theta = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 140)
    xy = RIGHT + A * np.column_stack([np.cos(theta), np.sin(theta)])
    ax.plot(xy[:, 0], xy[:, 1], color="black", linewidth=linewidth)
    theta = np.linspace(0.0, math.pi, 140)
    xy = UPPER + A * np.column_stack([np.cos(theta), np.sin(theta)])
    ax.plot(xy[:, 0], xy[:, 1], color="black", linewidth=linewidth)
    theta = np.linspace(math.pi, 1.5 * math.pi, 120)
    xy = FILLET + RF * np.column_stack([np.cos(theta), np.sin(theta)])
    ax.plot(xy[:, 0], xy[:, 1], color="black", linewidth=linewidth)


def write_summary(path: Path, rows: list[tuple[str, int, int, int, int]]) -> None:
    lines = ["label,N,nodes,q4_elements,other_elements"]
    for row in rows:
        lines.append(",".join(str(value) for value in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
