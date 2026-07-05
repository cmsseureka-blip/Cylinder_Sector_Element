from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"

RI = 0.0125
A = 0.03
LOWER = np.array([0.03, 0.03], dtype=float)
UPPER = np.array([0.03, 0.20], dtype=float)
RIGHT = np.array([0.20, 0.03], dtype=float)
FILLET_CENTER = np.array([0.09, 0.09], dtype=float)
FILLET_RADIUS = 0.03
HOLE_CENTERS = (LOWER, UPPER, RIGHT)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    levels = [
        ("Coarse", 4),
        ("Medium", 6),
        ("Fine", 9),
        ("Very fine", 23),
        ("Reference", 50),
    ]
    fig = plt.figure(figsize=(8.2, 6.7), constrained_layout=True)
    subfigs = fig.subfigures(2, 1, height_ratios=[1.0, 0.75])
    top = subfigs[0].subplots(1, 4)
    bottom = subfigs[1].subplots(1, 3)
    axes = [top[0], top[1], top[2], top[3], bottom[1]]
    for ax, (label, n) in zip(axes, levels):
        draw_reference_style_mesh(ax, n)
        approx_elems = estimate_visual_element_count(n)
        ax.set_title(f"{label} Q4-only (N={n})\n~{approx_elems:,} visual Q4 cells", fontsize=8)
    bottom[0].axis("off")
    bottom[2].axis("off")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-0.006, 0.235)
        ax.set_ylim(-0.006, 0.235)
        ax.axis("off")
    stem = OUT / "strap_reference_style_q4_only_sweep_mesh_levels"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(stem.with_suffix(".png"))


def draw_reference_style_mesh(ax, n: int) -> None:
    h = A / n
    line_color = "#8a8a8a"
    line_width = 0.34 if n <= 9 else 0.16
    boundary_width = 0.82 if n <= 9 else 0.48

    draw_background_sweep_lines(ax, h, line_color, line_width)
    draw_hole_o_grids(ax, n, line_color, line_width)
    draw_boundaries(ax, boundary_width)


def inside_domain(point: np.ndarray) -> bool:
    x, y = float(point[0]), float(point[1])
    in_vertical = 0.0 <= x <= 2.0 * A and 0.0 <= y <= UPPER[1]
    in_horizontal = 0.0 <= y <= 2.0 * A and 0.0 <= x <= RIGHT[0]
    in_upper_cap = np.linalg.norm(point - UPPER) <= A + 1.0e-12 and y >= UPPER[1] - 1.0e-12
    in_right_cap = np.linalg.norm(point - RIGHT) <= A + 1.0e-12 and x >= RIGHT[0] - 1.0e-12
    in_shape = in_vertical or in_horizontal or in_upper_cap or in_right_cap
    if not in_shape:
        return False
    for center in HOLE_CENTERS:
        if np.linalg.norm(point - center) < RI - 1.0e-12:
            return False
    return True


def in_hole_collar(point: np.ndarray) -> bool:
    for center in HOLE_CENTERS:
        if np.linalg.norm(point - center) < A - 1.0e-12:
            return True
    return False


def draw_background_sweep_lines(ax, h: float, color: str, linewidth: float) -> None:
    xs = np.arange(0.0, RIGHT[0] + A + 0.5 * h, h)
    ys = np.arange(0.0, UPPER[1] + A + 0.5 * h, h)
    for x in xs:
        points = np.column_stack([np.full(900, x), np.linspace(0.0, UPPER[1] + A, 900)])
        draw_clipped_polyline(ax, points, color, linewidth, skip_collar=True)
    for y in ys:
        points = np.column_stack([np.linspace(0.0, RIGHT[0] + A, 900), np.full(900, y)])
        draw_clipped_polyline(ax, points, color, linewidth, skip_collar=True)


def draw_clipped_polyline(ax, points: np.ndarray, color: str, linewidth: float, *, skip_collar: bool) -> None:
    current: list[np.ndarray] = []
    for point in points:
        valid = inside_domain(point) and (not skip_collar or not in_hole_collar(point))
        if valid:
            current.append(point.copy())
        elif current:
            flush_segment(ax, current, color, linewidth)
            current = []
    if current:
        flush_segment(ax, current, color, linewidth)


def flush_segment(ax, segment: list[np.ndarray], color: str, linewidth: float) -> None:
    if len(segment) < 2:
        return
    data = np.asarray(segment, dtype=float)
    if np.linalg.norm(data[-1] - data[0]) <= 1.0e-6:
        return
    ax.plot(data[:, 0], data[:, 1], color=color, linewidth=linewidth)


def draw_hole_o_grids(ax, n: int, color: str, linewidth: float) -> None:
    rings = max(2, int(round((A - RI) / (A / n))))
    angles = np.linspace(0.0, 2.0 * math.pi, 4 * n + 1)
    radii = np.linspace(RI, A, rings + 1)
    for center in HOLE_CENTERS:
        for radius in radii[1:-1]:
            theta = np.linspace(0.0, 2.0 * math.pi, 260)
            xy = center + radius * np.column_stack([np.cos(theta), np.sin(theta)])
            draw_clipped_polyline(ax, xy, color, linewidth, skip_collar=False)
        for theta in angles[:-1]:
            p0 = center + RI * np.array([math.cos(theta), math.sin(theta)])
            p1 = center + A * np.array([math.cos(theta), math.sin(theta)])
            points = np.linspace(p0, p1, 80)
            draw_clipped_polyline(ax, points, color, linewidth, skip_collar=False)


def draw_inner_fillet_grid(ax, n: int, color: str, linewidth: float) -> None:
    h = A / n
    outer_radius = min(FILLET_RADIUS + A, math.sqrt(2.0) * A)
    radii = np.arange(FILLET_RADIUS + h, outer_radius + 0.5 * h, h)
    theta = np.linspace(math.pi, 1.5 * math.pi, 180)
    for radius in radii:
        xy = FILLET_CENTER + radius * np.column_stack([np.cos(theta), np.sin(theta)])
        draw_clipped_polyline(ax, xy, color, linewidth, skip_collar=True)
    for th in np.linspace(math.pi, 1.5 * math.pi, max(2, n) + 1):
        p0 = FILLET_CENTER + FILLET_RADIUS * np.array([math.cos(th), math.sin(th)])
        p1 = FILLET_CENTER + outer_radius * np.array([math.cos(th), math.sin(th)])
        points = np.linspace(p0, p1, 80)
        draw_clipped_polyline(ax, points, color, linewidth, skip_collar=True)


def draw_boundaries(ax, linewidth: float) -> None:
    boundary_color = "#111111"
    ax.plot([0.0, 0.0], [0.0, UPPER[1]], color=boundary_color, linewidth=linewidth)
    ax.plot([0.0, RIGHT[0]], [0.0, 0.0], color=boundary_color, linewidth=linewidth)
    ax.plot([2.0 * A, 2.0 * A], [UPPER[1], FILLET_CENTER[1]], color=boundary_color, linewidth=linewidth)
    ax.plot([FILLET_CENTER[0], RIGHT[0]], [2.0 * A, 2.0 * A], color=boundary_color, linewidth=linewidth)
    theta = np.linspace(math.pi, 0.0, 180)
    xy = UPPER + A * np.column_stack([np.cos(theta), np.sin(theta)])
    ax.plot(xy[:, 0], xy[:, 1], color=boundary_color, linewidth=linewidth)
    theta = np.linspace(0.5 * math.pi, -0.5 * math.pi, 180)
    xy = RIGHT + A * np.column_stack([np.cos(theta), np.sin(theta)])
    ax.plot(xy[:, 0], xy[:, 1], color=boundary_color, linewidth=linewidth)
    theta = np.linspace(math.pi, 1.5 * math.pi, 140)
    xy = FILLET_CENTER + FILLET_RADIUS * np.column_stack([np.cos(theta), np.sin(theta)])
    ax.plot(xy[:, 0], xy[:, 1], color=boundary_color, linewidth=linewidth)
    for center in HOLE_CENTERS:
        theta = np.linspace(0.0, 2.0 * math.pi, 220)
        xy = center + RI * np.column_stack([np.cos(theta), np.sin(theta)])
        ax.fill(xy[:, 0], xy[:, 1], color="white", zorder=8)
        ax.plot(xy[:, 0], xy[:, 1], color=boundary_color, linewidth=linewidth, zorder=9)


def estimate_visual_element_count(n: int) -> int:
    h = A / n
    area = 2.0 * (2.0 * A * 0.20) + math.pi * A**2 - (2.0 * A) ** 2
    area += 0.25 * math.pi * FILLET_RADIUS**2
    area -= 3.0 * math.pi * RI**2
    return max(1, int(round(area / (h * h))))


if __name__ == "__main__":
    main()
