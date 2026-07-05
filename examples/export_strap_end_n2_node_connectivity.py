from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_OUT = ROOT / "inputs"
DATA_OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"
PYTHON = sys.executable


def main() -> None:
    args = parse_args()
    INPUT_OUT.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    swept_nodes, swept_elements = swept_q4_end()
    hybrid_nodes, hybrid_elements = hybrid_as6_c5_end()

    swept_txt = INPUT_OUT / "strap_end_n2_swept_q4_node_connectivity.txt"
    hybrid_txt = INPUT_OUT / "strap_end_n2_hybrid_as6_c5_node_connectivity.txt"
    combined_txt = INPUT_OUT / "strap_end_n2_node_connectivity_input.txt"

    swept_block = format_deck("strap_end_swept_q4_n2", swept_nodes, swept_elements)
    hybrid_block = format_deck("strap_end_hybrid_as6_c5_n2", hybrid_nodes, hybrid_elements)
    swept_txt.write_text(swept_block, encoding="utf-8")
    hybrid_txt.write_text(hybrid_block, encoding="utf-8")
    combined_txt.write_text(swept_block + "\n\n" + hybrid_block, encoding="utf-8")

    write_csv(DATA_OUT / "strap_end_n2_swept_q4_nodes.csv", swept_nodes, "nodes")
    write_csv(DATA_OUT / "strap_end_n2_swept_q4_elements.csv", swept_elements, "elements")
    write_csv(DATA_OUT / "strap_end_n2_hybrid_as6_c5_nodes.csv", hybrid_nodes, "nodes")
    write_csv(DATA_OUT / "strap_end_n2_hybrid_as6_c5_elements.csv", hybrid_elements, "elements")
    draw_end_figure(
        swept_nodes,
        swept_elements,
        hybrid_nodes,
        hybrid_elements,
        DATA_OUT / "strap_end_n2_node_connectivity",
    )
    if args.check:
        subprocess.run(
            [
                PYTHON,
                str(ROOT / "examples" / "check_exported_node_connectivity_input.py"),
                "--input",
                str(combined_txt),
            ],
            cwd=str(ROOT),
            check=True,
        )

    print(combined_txt)
    print(DATA_OUT / "strap_end_n2_node_connectivity.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the isolated strap-end N=2 topology.")
    parser.add_argument("--check", action="store_true", help="Run the input checker after exporting.")
    return parser.parse_args()


def swept_q4_end() -> tuple[dict[int, tuple[float, float]], list[tuple[str, tuple[int, ...]]]]:
    nodes = {
        1: (0.0, 1.0),
        2: (1.0, 0.0),
        3: (0.0, -1.0),
        4: (-1.0, 0.0),
        5: (0.0, 2.0),
        6: (2.0, 0.0),
        7: (0.0, -2.0),
        8: (-2.0, 0.0),
        9: (-2.0, -2.0),
        10: (-2.0, 2.0),
        11: (-1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)),
        12: (-1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)),
    }
    elements = [
        ("Q4", (1, 5, 6, 2)),
        ("Q4", (2, 6, 7, 3)),
        ("Q4", (3, 7, 9, 12)),
        ("Q4", (9, 8, 4, 12)),
        ("Q4", (8, 10, 11, 4)),
        ("Q4", (5, 1, 11, 10)),
    ]
    return nodes, elements


def hybrid_as6_c5_end() -> tuple[dict[int, tuple[float, float]], list[tuple[str, tuple[int, ...]]]]:
    rt2 = math.sqrt(2.0)
    c22 = math.cos(math.radians(22.5))
    s22 = math.sin(math.radians(22.5))
    nodes = {
        1: (0.0, 1.0),
        2: (-1.0 / rt2, 1.0 / rt2),
        3: (-1.0, 0.0),
        4: (-1.0 / rt2, -1.0 / rt2),
        5: (0.0, -1.0),
        6: (1.0, 0.0),
        7: (1.0 / rt2, 1.0 / rt2),
        8: (1.0 / rt2, -1.0 / rt2),
        9: (0.0, 2.0),
        10: (rt2, rt2),
        11: (2.0, 0.0),
        12: (rt2, -rt2),
        13: (0.0, -2.0),
        14: (-2.0, 0.0),
        15: (-s22, c22),
        16: (-2.0, 2.0),
        17: (-c22, s22),
        18: (-c22, -s22),
        19: (-2.0, -2.0),
        20: (-s22, -c22),
    }
    elements = [
        ("C5", (1, 15, 2, 16, 9)),
        ("C5", (3, 18, 4, 19, 14)),
        ("AS6", (6, 11, 7, 10, 1, 9)),
        ("AS6", (5, 13, 8, 12, 6, 11)),
        ("C5", (2, 17, 3, 14, 16)),
        ("C5", (4, 20, 5, 13, 19)),
    ]
    return nodes, elements


def format_deck(
    mesh_name: str,
    nodes: dict[int, tuple[float, float]],
    elements: list[tuple[str, tuple[int, ...]]],
) -> str:
    counts: dict[str, int] = {}
    for kind, _ in elements:
        counts[kind] = counts.get(kind, 0) + 1
    lines = [
        f"# mesh = {mesh_name}",
        "# node_id and element connectivity are 1-based.",
        "# normalized strap-end coordinates: inner radius = 1, outer radius = 2.",
        "[meta]",
        "N = 2",
        "inner_radius = 1.0",
        "outer_radius = 2.0",
        f"node_count = {len(nodes)}",
        f"element_count = {len(elements)}",
    ]
    for key, value in sorted(counts.items()):
        lines.append(f"{key}_elements = {value}")
    lines += ["", "[nodes]", "# node_id, x, y"]
    for node_id, (x, y) in sorted(nodes.items()):
        lines.append(f"{node_id}, {x:.12g}, {y:.12g}")
    lines += ["", "[elements]", "# element_id, kind, node_ids"]
    for element_id, (kind, conn) in enumerate(elements, start=1):
        lines.append(f"{element_id}, {kind}, {' '.join(str(node) for node in conn)}")
    return "\n".join(lines) + "\n"


def write_csv(path: Path, data, kind: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if kind == "nodes":
            writer.writerow(["node_id", "x", "y"])
            for node_id, (x, y) in sorted(data.items()):
                writer.writerow([node_id, x, y])
        else:
            writer.writerow(["element_id", "kind", "node_ids_1_based"])
            for element_id, (element_kind, conn) in enumerate(data, start=1):
                writer.writerow([element_id, element_kind, " ".join(str(node) for node in conn)])


def draw_end_figure(
    swept_nodes: dict[int, tuple[float, float]],
    swept_elements: list[tuple[str, tuple[int, ...]]],
    hybrid_nodes: dict[int, tuple[float, float]],
    hybrid_elements: list[tuple[str, tuple[int, ...]]],
    stem: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8), constrained_layout=True)
    draw_mesh(axes[0], hybrid_nodes, hybrid_elements, "strap end: Q4 + C5/AS6, N=2")
    draw_mesh(axes[1], swept_nodes, swept_elements, "strap end: swept Q4, N=2 chordal")
    for ax in axes:
        draw_reference_circles(ax)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-2.25, 2.25)
        ax.set_ylim(-2.25, 2.25)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_mesh(ax, nodes, elements, title: str) -> None:
    ax.set_title(title, fontsize=9)
    for element_id, (kind, conn) in enumerate(elements, start=1):
        points = element_boundary_points(kind, nodes, conn)
        face, edge = style(kind)
        ax.fill(points[:, 0], points[:, 1], facecolor=face, edgecolor=edge, linewidth=0.75)
        centroid = element_label_point(kind, nodes, conn, points)
        ax.text(float(centroid[0]), float(centroid[1]), f"e{element_id}", fontsize=7, ha="center", va="center")
    for node_id, point in nodes.items():
        x, y = point
        ax.plot(x, y, "o", ms=2.4, color="black")
        ax.text(x + 0.035, y + 0.035, str(node_id), fontsize=7)


def element_boundary_points(kind: str, nodes, conn: tuple[int, ...], samples: int = 36) -> np.ndarray:
    if kind == "C5":
        s_forward = np.linspace(0.0, 1.0, samples)
        r_forward = np.linspace(0.0, 1.0, max(8, samples // 4))
        parts = [
            np.asarray([c5_map(nodes, conn, 0.0, s) for s in s_forward]),
            np.asarray([c5_map(nodes, conn, r, 1.0) for r in r_forward[1:]]),
            np.asarray([c5_map(nodes, conn, 1.0, s) for s in s_forward[-2::-1]]),
            np.asarray([c5_map(nodes, conn, r, 0.0) for r in r_forward[-2:0:-1]]),
        ]
        return np.vstack(parts)
    if kind == "AS6":
        s_forward = np.linspace(0.0, 1.0, samples)
        r_forward = np.linspace(0.0, 1.0, max(8, samples // 4))
        parts = [
            np.asarray([as6_map(nodes, conn, 0.0, s) for s in s_forward]),
            np.asarray([as6_map(nodes, conn, r, 1.0) for r in r_forward[1:]]),
            np.asarray([as6_map(nodes, conn, 1.0, s) for s in s_forward[-2::-1]]),
            np.asarray([as6_map(nodes, conn, r, 0.0) for r in r_forward[-2:0:-1]]),
        ]
        return np.vstack(parts)
    return np.asarray([nodes[node] for node in conn], dtype=float)


def element_label_point(kind: str, nodes, conn: tuple[int, ...], boundary: np.ndarray) -> np.ndarray:
    if kind == "C5":
        return c5_map(nodes, conn, 0.45, 0.5)
    if kind == "AS6":
        return as6_map(nodes, conn, 0.5, 0.5)
    return boundary.mean(axis=0)


def c5_map(nodes, conn: tuple[int, ...], r: float, s: float) -> np.ndarray:
    # C5 ordering: nodes 1--2--3 on the trigonometric curved side,
    # node 4 at (r,s)=(1,1), and node 5 at (r,s)=(1,0).
    x1 = np.asarray(nodes[conn[0]], dtype=float)
    x2 = np.asarray(nodes[conn[1]], dtype=float)
    x3 = np.asarray(nodes[conn[2]], dtype=float)
    x4 = np.asarray(nodes[conn[3]], dtype=float)
    x5 = np.asarray(nodes[conn[4]], dtype=float)
    psi = trig_basis(float(s), curved_span_angle([x1, x2, x3]))
    curved = psi[0] * x1 + psi[1] * x2 + psi[2] * x3
    straight = float(s) * x4 + (1.0 - float(s)) * x5
    return (1.0 - float(r)) * curved + float(r) * straight


def as6_map(nodes, conn: tuple[int, ...], r: float, s: float) -> np.ndarray:
    # AS6 ordering: inner/outer node pairs at s=0, s=1/2, and s=1.
    x_inner_0 = np.asarray(nodes[conn[0]], dtype=float)
    x_outer_0 = np.asarray(nodes[conn[1]], dtype=float)
    x_inner_m = np.asarray(nodes[conn[2]], dtype=float)
    x_outer_m = np.asarray(nodes[conn[3]], dtype=float)
    x_inner_1 = np.asarray(nodes[conn[4]], dtype=float)
    x_outer_1 = np.asarray(nodes[conn[5]], dtype=float)
    psi = trig_basis(float(s), curved_span_angle([x_inner_0, x_inner_m, x_inner_1]))
    inner = psi[0] * x_inner_0 + psi[1] * x_inner_m + psi[2] * x_inner_1
    outer = psi[0] * x_outer_0 + psi[1] * x_outer_m + psi[2] * x_outer_1
    return (1.0 - float(r)) * inner + float(r) * outer


def trig_basis(s: float, angle: float) -> np.ndarray:
    a = 0.5 * angle
    den_cos = 1.0 - math.cos(a)
    den_sin = math.sin(a)
    alpha = angle * (float(s) - 0.5)
    one_minus_cos = 1.0 - math.cos(alpha)
    sin_alpha = math.sin(alpha)
    return np.asarray(
        [
            0.5 * (one_minus_cos / den_cos - sin_alpha / den_sin),
            1.0 - one_minus_cos / den_cos,
            0.5 * (one_minus_cos / den_cos + sin_alpha / den_sin),
        ],
        dtype=float,
    )


def curved_span_angle(points: list[np.ndarray]) -> float:
    start = math.atan2(float(points[0][1]), float(points[0][0]))
    end = math.atan2(float(points[2][1]), float(points[2][0]))
    mid = math.atan2(float(points[1][1]), float(points[1][0]))
    span = (end - start) % (2.0 * math.pi)
    mid_span = (mid - start) % (2.0 * math.pi)
    if mid_span > span:
        span = -((start - end) % (2.0 * math.pi))
    return float(abs(span))


def draw_reference_circles(ax) -> None:
    theta = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 160)
    full = np.linspace(0.0, 2.0 * math.pi, 240)
    ax.plot(np.cos(full), np.sin(full), "--", color="black", linewidth=0.45, alpha=0.7)
    ax.plot(2.0 * np.cos(theta), 2.0 * np.sin(theta), "--", color="black", linewidth=0.45, alpha=0.7)


def style(kind: str) -> tuple[str, str]:
    if kind == "Q4":
        return "#ffffff", "#2b6cb0"
    if kind == "AS6":
        return "#ffd8bd", "#c2410c"
    if kind == "C5":
        return "#d9ecff", "#2b6cb0"
    return "#f4f4f5", "#6b7280"


if __name__ == "__main__":
    main()
