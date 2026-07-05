from __future__ import annotations

import collections
import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon as MplPolygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from run_strap_uniform_q4_cutcell_study import (  # noqa: E402
    MODES,
    build_uniform_q4_cutcell_strap,
    element_polygon,
    mesh_cell_style,
)
from strap_input import DEFAULT_INPUT, load_strap_input  # noqa: E402

OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"


class VisualQ4Mesh:
    def __init__(self) -> None:
        self.nodes: list[tuple[float, float]] = []
        self.node_map: dict[tuple[float, float], int] = {}
        self.elements: list[tuple[int, int, int, int]] = []

    def add_node(self, point: np.ndarray | tuple[float, float]) -> int:
        x, y = np.asarray(point, dtype=float)
        key = (round(float(x), 10), round(float(y), 10))
        if key not in self.node_map:
            self.node_map[key] = len(self.nodes)
            self.nodes.append((float(x), float(y)))
        return self.node_map[key]

    @property
    def node_array(self) -> np.ndarray:
        return np.asarray(self.nodes, dtype=float)


def main() -> None:
    args = parse_args()
    config = load_strap_input(args.input)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = len(config.mesh_levels)
    fig, axes = plt.subplots(rows, 4, figsize=(12.0, 3.1 * rows), constrained_layout=True)
    if rows == 1:
        axes = np.asarray([axes])
    for row, level in enumerate(config.mesh_levels):
        name, n, target_h = level.label, level.n, level.target_h
        q4_mesh = build_swept_q4_mesh(n, target_h=target_h)
        audit = audit_q4_mesh(q4_mesh)
        hybrid = build_uniform_q4_cutcell_strap(n, mode=MODES[1], target_h=target_h)
        draw_q4_mesh(axes[row, 0], q4_mesh)
        axes[row, 0].set_title(
            f"swept only-Q4, {name}, h={target_h:g}\n"
            f"{len(q4_mesh.nodes)} nodes, {len(q4_mesh.elements)} Q4, hang={audit['hanging_edges']}",
            fontsize=9,
        )
        draw_hybrid_mesh(axes[row, 1], hybrid)
        axes[row, 1].set_title(
            f"Q4 + AS6/C5, {name}, h={target_h:g}\n"
            f"{len(hybrid.nodes)} nodes, {len(hybrid.elements)} elems",
            fontsize=9,
        )
        draw_q4_mesh(axes[row, 2], q4_mesh, zoom=True)
        axes[row, 2].set_title(f"swept Q4 zoom, {name}", fontsize=9)
        draw_hybrid_mesh(axes[row, 3], hybrid, zoom=True)
        axes[row, 3].set_title(f"hybrid zoom, {name}", fontsize=9)
        print(
            {
                "N": n,
                "nodes": len(q4_mesh.nodes),
                "q4_elements": len(q4_mesh.elements),
                **audit,
            }
        )

    stem = OUT / "strap_swept_q4_vs_hybrid_meshes"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(stem.with_suffix(".png"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw swept-Q4 versus AS6/C5 strap meshes.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to a key-value text input file.",
    )
    return parser.parse_args()


def build_swept_q4_mesh(n: int, target_h: float | None = None) -> VisualQ4Mesh:
    if target_h is None:
        pitch_multiplier = max(1, int(round(n / 3.0)))
        h = 0.01 / pitch_multiplier
    else:
        h = float(target_h)
    mesh = VisualQ4Mesh()
    hole_radius = 0.0125
    arm_half_width = 0.03
    lower = np.array([0.03, 0.03], dtype=float)
    upper = np.array([0.03, 0.20], dtype=float)
    right = np.array([0.20, 0.03], dtype=float)
    collar_layers = max(1, int(round((arm_half_width - hole_radius) / h)))
    add_swept_hole(mesh, lower, hole_radius, square_boundary(lower, arm_half_width, h), collar_layers)
    add_swept_hole(mesh, upper, hole_radius, upper_boundary(upper, arm_half_width, h), collar_layers)
    add_swept_hole(mesh, right, hole_radius, right_boundary(right, arm_half_width, h), collar_layers)
    add_rect_grid(mesh, 0.0, 0.06, 0.06, 0.17, h)
    add_rect_grid(mesh, 0.06, 0.17, 0.0, 0.06, h)
    remove_duplicate_q4_elements(mesh)
    return mesh


def add_rect_grid(mesh: VisualQ4Mesh, x0: float, x1: float, y0: float, y1: float, h: float) -> None:
    xs = grid_values(x0, x1, h)
    ys = grid_values(y0, y1, h)
    ids = np.empty((len(ys), len(xs)), dtype=int)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            ids[iy, ix] = mesh.add_node((float(x), float(y)))
    for iy in range(len(ys) - 1):
        for ix in range(len(xs) - 1):
            mesh.elements.append((int(ids[iy, ix]), int(ids[iy, ix + 1]), int(ids[iy + 1, ix + 1]), int(ids[iy + 1, ix])))


def grid_values(a: float, b: float, h: float) -> np.ndarray:
    if abs(b - a) <= 1.0e-14:
        return np.asarray([float(a)], dtype=float)
    divisions = max(1, int(round(abs(b - a) / h)))
    values = np.linspace(float(a), float(b), divisions + 1)
    values[np.abs(values) < 1.0e-12] = 0.0
    return values


def square_boundary(center: np.ndarray, half_width: float, h: float) -> list[np.ndarray]:
    cx, cy = center
    points: list[np.ndarray] = []
    points += [np.array([cx + half_width, y]) for y in grid_values(cy, cy + half_width, h)[:-1]]
    points += [np.array([x, cy + half_width]) for x in grid_values(cx + half_width, cx - half_width, h)[:-1]]
    points += [np.array([cx - half_width, y]) for y in grid_values(cy + half_width, cy - half_width, h)[:-1]]
    points += [np.array([x, cy - half_width]) for x in grid_values(cx - half_width, cx + half_width, h)[:-1]]
    points += [np.array([cx + half_width, y]) for y in grid_values(cy - half_width, cy, h)[:-1]]
    return unique_ordered(points)


def upper_boundary(center: np.ndarray, radius: float, h: float) -> list[np.ndarray]:
    cx, cy = center
    points: list[np.ndarray] = []
    arc_count = max(4, int(round(math.pi * radius / h)))
    points += [
        np.array([cx + radius * math.cos(theta), cy + radius * math.sin(theta)])
        for theta in np.linspace(0.0, math.pi, arc_count + 1)[:-1]
    ]
    points += [np.array([cx - radius, y]) for y in grid_values(cy, cy - radius, h)[:-1]]
    points += [np.array([x, cy - radius]) for x in grid_values(cx - radius, cx + radius, h)[:-1]]
    points += [np.array([cx + radius, y]) for y in grid_values(cy - radius, cy, h)[:-1]]
    return unique_ordered(points)


def right_boundary(center: np.ndarray, radius: float, h: float) -> list[np.ndarray]:
    cx, cy = center
    points: list[np.ndarray] = []
    arc_count = max(4, int(round(math.pi * radius / h)))
    points += [
        np.array([cx + radius * math.cos(theta), cy + radius * math.sin(theta)])
        for theta in np.linspace(-0.5 * math.pi, 0.5 * math.pi, arc_count + 1)[:-1]
    ]
    points += [np.array([x, cy + radius]) for x in grid_values(cx, cx - radius, h)[:-1]]
    points += [np.array([cx - radius, y]) for y in grid_values(cy + radius, cy - radius, h)[:-1]]
    points += [np.array([x, cy - radius]) for x in grid_values(cx - radius, cx, h)[:-1]]
    return unique_ordered(points)


def unique_ordered(points: list[np.ndarray], tolerance: float = 1.0e-10) -> list[np.ndarray]:
    result: list[np.ndarray] = []
    for point in points:
        p = np.asarray(point, dtype=float)
        if not result or np.linalg.norm(p - result[-1]) > tolerance:
            result.append(p)
    if len(result) > 1 and np.linalg.norm(result[0] - result[-1]) <= tolerance:
        result.pop()
    return result


def add_swept_hole(
    mesh: VisualQ4Mesh,
    center: np.ndarray,
    inner_radius: float,
    outer_points: list[np.ndarray],
    layers: int,
) -> None:
    center = np.asarray(center, dtype=float)
    angles = [math.atan2(point[1] - center[1], point[0] - center[0]) for point in outer_points]
    inner_points = [
        center + inner_radius * np.array([math.cos(angle), math.sin(angle)], dtype=float)
        for angle in angles
    ]
    layer_ids: list[list[int]] = []
    for layer in range(layers + 1):
        alpha = layer / layers
        layer_ids.append(
            [
                mesh.add_node(inner + alpha * (outer - inner))
                for inner, outer in zip(inner_points, outer_points)
            ]
        )
    for layer in range(layers):
        for i in range(len(outer_points)):
            j = (i + 1) % len(outer_points)
            mesh.elements.append((layer_ids[layer][i], layer_ids[layer + 1][i], layer_ids[layer + 1][j], layer_ids[layer][j]))


def remove_duplicate_q4_elements(mesh: VisualQ4Mesh) -> None:
    seen: set[tuple[int, ...]] = set()
    unique: list[tuple[int, int, int, int]] = []
    for element in mesh.elements:
        key = tuple(sorted(element))
        if key in seen:
            continue
        seen.add(key)
        unique.append(element)
    mesh.elements = unique


def audit_q4_mesh(mesh: VisualQ4Mesh) -> dict[str, int]:
    nodes = mesh.node_array
    edge_count: collections.Counter[tuple[int, int]] = collections.Counter()
    for element in mesh.elements:
        for i in range(4):
            edge_count[tuple(sorted((element[i], element[(i + 1) % 4])))] += 1
    hanging_edges = 0
    for element in mesh.elements:
        for i in range(4):
            a_id = element[i]
            b_id = element[(i + 1) % 4]
            a = nodes[a_id]
            b = nodes[b_id]
            lo = np.minimum(a, b) - 1.0e-8
            hi = np.maximum(a, b) + 1.0e-8
            candidates = np.where(
                (nodes[:, 0] >= lo[0])
                & (nodes[:, 0] <= hi[0])
                & (nodes[:, 1] >= lo[1])
                & (nodes[:, 1] <= hi[1])
            )[0]
            segment = b - a
            length = float(np.linalg.norm(segment))
            if length <= 1.0e-12:
                continue
            for node_id in candidates:
                if int(node_id) in (a_id, b_id):
                    continue
                point = nodes[int(node_id)]
                cross = abs(float(np.cross(segment, point - a))) / length
                dot = float(np.dot(point - a, segment))
                if cross <= 1.0e-8 and 1.0e-8 < dot < float(np.dot(segment, segment)) - 1.0e-8:
                    hanging_edges += 1
                    break
    return {
        "over_connected_edges": sum(1 for count in edge_count.values() if count > 2),
        "hanging_edges": hanging_edges,
    }


def draw_q4_mesh(ax, mesh: VisualQ4Mesh, *, zoom: bool = False) -> None:
    nodes = mesh.node_array
    ax.set_aspect("equal")
    ax.axis("off")
    for element in mesh.elements:
        ax.add_patch(
            MplPolygon(
                nodes[list(element)],
                closed=True,
                facecolor="#ffffff",
                edgecolor="#6f6f6f",
                linewidth=0.18,
            )
        )
    draw_q4_chord_holes(ax, mesh)
    set_view(ax, zoom)


def draw_hybrid_mesh(ax, mesh, *, zoom: bool = False) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    for element in mesh.elements:
        face, edge, linewidth = mesh_cell_style(mesh, element)
        ax.add_patch(
            MplPolygon(
                element_polygon(mesh, element),
                closed=True,
                facecolor=face,
                edgecolor=edge,
                linewidth=linewidth,
            )
        )
    draw_holes(ax)
    set_view(ax, zoom)


def draw_q4_chord_holes(ax, mesh: VisualQ4Mesh) -> None:
    nodes = mesh.node_array
    centers = (
        np.array([0.03, 0.03], dtype=float),
        np.array([0.03, 0.20], dtype=float),
        np.array([0.20, 0.03], dtype=float),
    )
    radius = 0.0125
    for center in centers:
        for element in mesh.elements:
            for i in range(4):
                a = nodes[element[i]]
                b = nodes[element[(i + 1) % 4]]
                da = abs(float(np.linalg.norm(a - center)) - radius)
                db = abs(float(np.linalg.norm(b - center)) - radius)
                if da <= 1.0e-8 and db <= 1.0e-8:
                    ax.plot(
                        [float(a[0]), float(b[0])],
                        [float(a[1]), float(b[1])],
                        color="#2b6cb0",
                        linewidth=0.46,
                        zorder=9,
                    )


def draw_holes(ax) -> None:
    for center in ((0.03, 0.03), (0.03, 0.20), (0.20, 0.03)):
        ax.add_patch(
            Circle(
                center,
                0.0125,
                facecolor="white",
                edgecolor="#2b6cb0",
                linewidth=0.46,
                zorder=9,
            )
        )


def set_view(ax, zoom: bool) -> None:
    if zoom:
        ax.set_xlim(0.155, 0.232)
        ax.set_ylim(-0.008, 0.068)
    else:
        ax.set_xlim(-0.01, 0.24)
        ax.set_ylim(-0.01, 0.24)


if __name__ == "__main__":
    main()
