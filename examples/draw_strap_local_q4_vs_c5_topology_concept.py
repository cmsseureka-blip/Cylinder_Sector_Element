from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"

from strap_input import DEFAULT_INPUT, load_strap_input


def main() -> None:
    args = parse_args()
    config = load_strap_input(args.input)
    n = config.topology_segments
    if n != 2:
        raise ValueError("The current topology concept drawing is defined for topology_segments = 2.")
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    draw_as6_c5_topology(axes[0])
    draw_swept_q4_chordal(axes[1])
    axes[0].set_title(f"Q4 + C5/AS6, N={n}", fontsize=9)
    axes[1].set_title(f"swept Q4, N={n} chordal", fontsize=9)
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-2.25, 2.25)
        ax.set_ylim(-2.25, 2.25)
    stem = OUT / "strap_local_q4_vs_c5_topology_concept"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(stem.with_suffix(".png"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw the local Q4/C5/AS6 topology concept.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to a key-value text input file.",
    )
    return parser.parse_args()


def draw_swept_q4_chordal(ax) -> None:
    radius = 1.0
    outer_radius = 2.0
    blue = "#2b6cb0"
    true_theta = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 160)
    full_theta = np.linspace(0.0, 2.0 * math.pi, 220)
    ax.plot(radius * np.cos(full_theta), radius * np.sin(full_theta), "--", color="black", linewidth=0.65)
    ax.plot(outer_radius * np.cos(true_theta), outer_radius * np.sin(true_theta), "--", color="black", linewidth=0.65)

    outer = np.asarray(
        [
            [-outer_radius, outer_radius],
            [0.0, outer_radius],
            [outer_radius, 0.0],
            [0.0, -outer_radius],
            [-outer_radius, -outer_radius],
            [-outer_radius, outer_radius],
        ],
        dtype=float,
    )
    diamond = np.asarray(
        [
            [0.0, radius],
            [radius, 0.0],
            [0.0, -radius],
            [-radius, 0.0],
            [0.0, radius],
        ],
        dtype=float,
    )
    ax.plot(outer[:, 0], outer[:, 1], color=blue, linewidth=0.7)
    ax.plot(diamond[:, 0], diamond[:, 1], color=blue, linewidth=0.7)
    for a, b in (
        ((-outer_radius, outer_radius), (0.0, radius)),
        ((0.0, outer_radius), (0.0, radius)),
        ((0.0, outer_radius), (radius, 0.0)),
        ((outer_radius, 0.0), (radius, 0.0)),
        ((0.0, -outer_radius), (radius, 0.0)),
        ((0.0, -outer_radius), (0.0, -radius)),
        ((-outer_radius, -outer_radius), (0.0, -radius)),
        ((-outer_radius, 0.0), (-radius, 0.0)),
    ):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=blue, linewidth=0.7)


def draw_as6_c5_topology(ax) -> None:
    radius = 1.0
    outer_radius = 2.0
    draw_c5_left_block(ax, radius, outer_radius)
    draw_as6_right_cap(ax, radius, outer_radius)
    circle = np.column_stack(
        [
            radius * np.cos(np.linspace(0.0, 2.0 * math.pi, 160)),
            radius * np.sin(np.linspace(0.0, 2.0 * math.pi, 160)),
        ]
    )
    ax.plot(circle[:, 0], circle[:, 1], color="black", linewidth=0.95, zorder=5)


def draw_c5_left_block(ax, radius: float, outer_radius: float) -> None:
    color = "#2b6cb0"
    fill = "#d9ecff"

    top_arc = np.column_stack(
        [
            radius * np.cos(np.linspace(0.5 * math.pi, math.pi, 40)),
            radius * np.sin(np.linspace(0.5 * math.pi, math.pi, 40)),
        ]
    )
    top_cell = np.vstack(
        [
            [-outer_radius, outer_radius],
            [0.0, outer_radius],
            [0.0, radius],
            top_arc,
            [-outer_radius, 0.0],
        ]
    )
    ax.add_patch(Polygon(top_cell, closed=True, facecolor=fill, edgecolor=color, linewidth=0.75))

    bottom_arc = np.column_stack(
        [
            radius * np.cos(np.linspace(math.pi, 1.5 * math.pi, 40)),
            radius * np.sin(np.linspace(math.pi, 1.5 * math.pi, 40)),
        ]
    )
    bottom_cell = np.vstack(
        [
            [-outer_radius, 0.0],
            bottom_arc,
            [0.0, -radius],
            [0.0, -outer_radius],
            [-outer_radius, -outer_radius],
        ]
    )
    ax.add_patch(Polygon(bottom_cell, closed=True, facecolor=fill, edgecolor=color, linewidth=0.75))


def draw_as6_right_cap(ax, radius: float, outer_radius: float) -> None:
    for a0, a1 in ((-0.5 * math.pi, 0.0), (0.0, 0.5 * math.pi)):
        theta = np.linspace(a0, a1, 40)
        inner = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])
        outer = np.column_stack([outer_radius * np.cos(theta[::-1]), outer_radius * np.sin(theta[::-1])])
        ax.add_patch(
            Polygon(
                np.vstack([inner, outer]),
                closed=True,
                facecolor="#ffd8bd",
                edgecolor="#c2410c",
                linewidth=0.75,
            )
        )
    for radius_line in (radius, outer_radius):
        theta = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 120)
        ax.plot(radius_line * np.cos(theta), radius_line * np.sin(theta), color="#c2410c", linewidth=0.75)


def rectangle_intersection(theta: float, half_width: float) -> np.ndarray:
    direction = np.array([math.cos(theta), math.sin(theta)], dtype=float)
    candidates: list[tuple[float, np.ndarray]] = []
    for x in (-half_width, 0.0):
        if abs(direction[0]) > 1.0e-14:
            t = x / direction[0]
            y = t * direction[1]
            if t > 0.0 and -half_width - 1.0e-12 <= y <= half_width + 1.0e-12:
                candidates.append((t, np.array([x, y], dtype=float)))
    for y in (-half_width, half_width):
        if abs(direction[1]) > 1.0e-14:
            t = y / direction[1]
            x = t * direction[0]
            if t > 0.0 and -half_width - 1.0e-12 <= x <= 1.0e-12:
                candidates.append((t, np.array([x, y], dtype=float)))
    if not candidates:
        raise ValueError(f"no rectangle intersection for angle {theta}")
    return min(candidates, key=lambda item: item[0])[1]


if __name__ == "__main__":
    main()
