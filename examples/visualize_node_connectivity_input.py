from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from check_exported_node_connectivity_input import audit_block, format_report, parse_deck  # noqa: E402

OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = parse_deck(Path(args.input))
    rows = [audit_block(block) for block in blocks]
    stem = Path(args.output) if args.output else OUT / Path(args.input).with_suffix("").name
    if not stem.is_absolute():
        stem = ROOT / stem
    stem.parent.mkdir(parents=True, exist_ok=True)
    draw_blocks(blocks, rows, stem)
    report_path = stem.with_name(stem.name + "_report.txt")
    report_path.write_text(format_report(rows, args.input), encoding="utf-8")
    print(format_report(rows, args.input))
    print(stem.with_suffix(".png"))
    print(report_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a node/connectivity input deck.")
    parser.add_argument("--input", required=True, help="Path to the exported node/connectivity txt deck.")
    parser.add_argument("--output", default="", help="Output stem for PNG/PDF. Defaults to output folder.")
    return parser.parse_args()


def draw_blocks(blocks, rows, stem: Path) -> None:
    fig, axes = plt.subplots(1, len(blocks), figsize=(5.2 * len(blocks), 4.3), constrained_layout=True)
    if len(blocks) == 1:
        axes = [axes]
    for ax, block, row in zip(axes, blocks, rows):
        draw_block(ax, block, str(row["status"]))
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_block(ax, block, status: str) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{block.name}\n{status}", fontsize=9)
    for element_id, kind, conn in block.elements:
        points = boundary_points(block.nodes, kind, conn)
        face, edge = style(kind)
        ax.fill(points[:, 0], points[:, 1], facecolor=face, edgecolor=edge, linewidth=0.75)
        c = label_point(block.nodes, kind, conn, points)
        ax.text(c[0], c[1], f"e{element_id}", fontsize=6.5, ha="center", va="center")
    for node_id, point in block.nodes.items():
        x, y = point
        ax.plot(x, y, "o", ms=2.3, color="black")
        ax.text(x + 0.035, y + 0.035, str(node_id), fontsize=6.3)
    draw_reference_curves(ax, block)
    all_points = np.asarray(list(block.nodes.values()), dtype=float)
    pad = 0.18 * max(np.ptp(all_points[:, 0]), np.ptp(all_points[:, 1]), 1.0)
    ax.set_xlim(float(all_points[:, 0].min() - pad), float(all_points[:, 0].max() + pad))
    ax.set_ylim(float(all_points[:, 1].min() - pad), float(all_points[:, 1].max() + pad))


def boundary_points(nodes, kind: str, conn: tuple[int, ...], samples: int = 48) -> np.ndarray:
    if kind == "C5":
        s = np.linspace(0.0, 1.0, samples)
        r = np.linspace(0.0, 1.0, max(8, samples // 5))
        return np.vstack(
            [
                np.asarray([c5_map(nodes, conn, 0.0, value) for value in s]),
                np.asarray([c5_map(nodes, conn, value, 1.0) for value in r[1:]]),
                np.asarray([c5_map(nodes, conn, 1.0, value) for value in s[-2::-1]]),
                np.asarray([c5_map(nodes, conn, value, 0.0) for value in r[-2:0:-1]]),
            ]
        )
    if kind == "AS6":
        s = np.linspace(0.0, 1.0, samples)
        r = np.linspace(0.0, 1.0, max(8, samples // 5))
        return np.vstack(
            [
                np.asarray([as6_map(nodes, conn, 0.0, value) for value in s]),
                np.asarray([as6_map(nodes, conn, value, 1.0) for value in r[1:]]),
                np.asarray([as6_map(nodes, conn, 1.0, value) for value in s[-2::-1]]),
                np.asarray([as6_map(nodes, conn, value, 0.0) for value in r[-2:0:-1]]),
            ]
        )
    return np.asarray([nodes[node] for node in conn], dtype=float)


def label_point(nodes, kind: str, conn: tuple[int, ...], boundary: np.ndarray) -> np.ndarray:
    if kind == "C5":
        return c5_map(nodes, conn, 0.45, 0.5)
    if kind == "AS6":
        return as6_map(nodes, conn, 0.5, 0.5)
    return boundary.mean(axis=0)


def c5_map(nodes, conn: tuple[int, ...], r: float, s: float) -> np.ndarray:
    x1 = np.asarray(nodes[conn[0]], dtype=float)
    x2 = np.asarray(nodes[conn[1]], dtype=float)
    x3 = np.asarray(nodes[conn[2]], dtype=float)
    x4 = np.asarray(nodes[conn[3]], dtype=float)
    x5 = np.asarray(nodes[conn[4]], dtype=float)
    center = circle_center_from_three_points(x1, x2, x3)
    angle = curved_span_angle([x1, x2, x3], center)
    psi = trig_basis(float(s), angle)
    curved = psi[0] * x1 + psi[1] * x2 + psi[2] * x3
    straight = float(s) * x4 + (1.0 - float(s)) * x5
    return (1.0 - float(r)) * curved + float(r) * straight


def as6_map(nodes, conn: tuple[int, ...], r: float, s: float) -> np.ndarray:
    inner0 = np.asarray(nodes[conn[0]], dtype=float)
    outer0 = np.asarray(nodes[conn[1]], dtype=float)
    innerm = np.asarray(nodes[conn[2]], dtype=float)
    outerm = np.asarray(nodes[conn[3]], dtype=float)
    inner1 = np.asarray(nodes[conn[4]], dtype=float)
    outer1 = np.asarray(nodes[conn[5]], dtype=float)
    center = circle_center_from_three_points(inner0, innerm, inner1)
    angle = curved_span_angle([inner0, innerm, inner1], center)
    psi = trig_basis(float(s), angle)
    inner = psi[0] * inner0 + psi[1] * innerm + psi[2] * inner1
    outer = psi[0] * outer0 + psi[1] * outerm + psi[2] * outer1
    return (1.0 - float(r)) * inner + float(r) * outer


def curved_span_angle(points: list[np.ndarray], center: np.ndarray) -> float:
    shifted = [point - center for point in points]
    start = math.atan2(float(shifted[0][1]), float(shifted[0][0]))
    end = math.atan2(float(shifted[2][1]), float(shifted[2][0]))
    mid = math.atan2(float(shifted[1][1]), float(shifted[1][0]))
    span = (end - start) % (2.0 * math.pi)
    mid_span = (mid - start) % (2.0 * math.pi)
    if mid_span > span:
        span = -((start - end) % (2.0 * math.pi))
    return float(abs(span))


def circle_center_from_three_points(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    determinant = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(determinant) <= 1.0e-14:
        return np.zeros(2, dtype=float)
    ux = (
        (ax * ax + ay * ay) * (by - cy)
        + (bx * bx + by * by) * (cy - ay)
        + (cx * cx + cy * cy) * (ay - by)
    ) / determinant
    uy = (
        (ax * ax + ay * ay) * (cx - bx)
        + (bx * bx + by * by) * (ax - cx)
        + (cx * cx + cy * cy) * (bx - ax)
    ) / determinant
    return np.asarray([ux, uy], dtype=float)


def trig_basis(s: float, angle: float) -> np.ndarray:
    if angle <= 1.0e-12:
        raise ValueError("Degenerate trigonometric span")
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


def draw_reference_curves(ax, block) -> None:
    try:
        ri = float(block.meta.get("inner_radius", "1"))
        ro = float(block.meta.get("outer_radius", "2"))
    except ValueError:
        return
    theta = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 160)
    full = np.linspace(0.0, 2.0 * math.pi, 240)
    ax.plot(ri * np.cos(full), ri * np.sin(full), "--", color="black", linewidth=0.45, alpha=0.55)
    ax.plot(ro * np.cos(theta), ro * np.sin(theta), "--", color="black", linewidth=0.45, alpha=0.55)


def style(kind: str) -> tuple[str, str]:
    if kind == "Q4":
        return "#ffffff", "#2b6cb0"
    if kind == "AS6":
        return "#ffd8bd", "#c2410c"
    if kind == "C5":
        return "#d9ecff", "#2b6cb0"
    if kind == "C6":
        return "#e7f5ff", "#2563eb"
    return "#f4f4f5", "#6b7280"


if __name__ == "__main__":
    main()
