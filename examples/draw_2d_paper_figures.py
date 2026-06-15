"""Generate schematic figures for the annular-sector paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]


def _arrow(ax, p0, p1, color="#555555", lw=1.4):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            color=color,
            shrinkA=4,
            shrinkB=4,
        )
    )


def draw_affine_flow() -> None:
    out = ROOT / "output" / "trig_sector_candidate" / "coordinate_to_affine_flow_2d.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.0, 2.6))
    ax.set_axis_off()

    boxes = [
        (0.05, 0.52, 0.20, 0.28, "Angular reproduction", r"$1,\ \cos\theta,\ \sin\theta$"),
        (0.32, 0.52, 0.20, 0.28, "Coordinates contained", r"$1,\ x,\ y$"),
        (0.59, 0.52, 0.20, 0.28, "Affine field", r"$\mathbf{u}=\mathbf{A}\mathbf{x}+\mathbf{b}$"),
        (0.32, 0.12, 0.47, 0.20, "Finite-element checks", "rigid rotation  |  constant strain  |  patch consistency"),
    ]
    for x, y, w, h, title, body in boxes:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="#f7f7f7", edgecolor="#222222", linewidth=1.0))
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=10)

    _arrow(ax, (0.25, 0.66), (0.32, 0.66))
    _arrow(ax, (0.52, 0.66), (0.59, 0.66))
    _arrow(ax, (0.69, 0.52), (0.56, 0.32))
    ax.text(0.5, 0.94, "Coordinate reproduction implies affine completeness", ha="center", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def draw_transition6() -> None:
    out_pdf = ROOT / "output" / "transition_element" / "transition6_geometry_2d.pdf"
    out_png = ROOT / "output" / "transition_element" / "transition6_geometry_2d.png"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.set_aspect("equal")
    ax.set_axis_off()

    # Transition element: left edge is trigonometric, right edge is split-linear.
    left = np.array([[0.0, 0.0], [0.0, 0.5], [0.0, 1.0]])
    right = np.array([[2.0, 0.0], [2.0, 0.5], [2.0, 1.0]])
    trans_boundary = np.array([left[0], right[0], right[2], left[2], left[0]])

    ax.fill(trans_boundary[:, 0], trans_boundary[:, 1], facecolor="#f7f7f7", edgecolor="#222222", linewidth=1.3)
    ax.plot([left[1, 0], right[1, 0]], [left[1, 1], right[1, 1]], color="#999999", linestyle="--", linewidth=0.9)

    # Two Q4 elements attached to the split-linear side.
    q4_nodes = np.array(
        [
            [2.0, 0.0],
            [3.1, 0.0],
            [3.1, 0.5],
            [2.0, 0.5],
            [3.1, 1.0],
            [2.0, 1.0],
        ]
    )
    q4_lower = np.array([q4_nodes[0], q4_nodes[1], q4_nodes[2], q4_nodes[3], q4_nodes[0]])
    q4_upper = np.array([q4_nodes[3], q4_nodes[2], q4_nodes[4], q4_nodes[5], q4_nodes[3]])
    ax.fill(q4_lower[:, 0], q4_lower[:, 1], facecolor="#ffffff", edgecolor="#666666", linewidth=1.1)
    ax.fill(q4_upper[:, 0], q4_upper[:, 1], facecolor="#ffffff", edgecolor="#666666", linewidth=1.1)

    ax.scatter(left[:, 0], left[:, 1], s=46, facecolor="white", edgecolor="#222222", linewidth=1.3, zorder=4)
    ax.scatter(right[:, 0], right[:, 1], s=46, facecolor="#222222", edgecolor="#222222", linewidth=1.3, zorder=4)
    ax.scatter(q4_nodes[1:5, 0], q4_nodes[1:5, 1], s=34, facecolor="#ffffff", edgecolor="#666666", linewidth=1.0, zorder=4)

    for idx, (x, y) in enumerate(left, start=1):
        ax.text(x - 0.12, y, str(idx), ha="right", va="center", fontsize=8)
    for idx, (x, y) in enumerate(right, start=4):
        ax.text(x + 0.07, y, str(idx), ha="left", va="center", fontsize=8)

    ax.text(-0.22, 0.5, "trig6 edge\n3 nodes", ha="right", va="center", fontsize=9)
    ax.text(1.0, 1.13, "transition6", ha="center", va="bottom", fontsize=11)
    ax.text(2.55, 1.13, "two Q4 elements", ha="center", va="bottom", fontsize=10)
    ax.text(2.55, 0.25, "Q4-1", ha="center", va="center", fontsize=8, color="#555555")
    ax.text(2.55, 0.75, "Q4-2", ha="center", va="center", fontsize=8, color="#555555")

    ax.plot([2.08, 2.08], [0.0, 1.0], color="#d62728", linewidth=1.2)
    ax.plot([2.02, 2.08], [0.0, 0.0], color="#d62728", linewidth=1.2)
    ax.plot([2.02, 2.08], [1.0, 1.0], color="#d62728", linewidth=1.2)
    ax.text(2.18, 0.5, "split-linear side\nnodes 4-5-6", ha="left", va="center", fontsize=8, color="#d62728")

    ax.arrow(0.92, 0.16, 0.36, 0.0, head_width=0.035, head_length=0.08, color="#d62728", linewidth=1.1)
    ax.arrow(0.92, 0.16, 0.0, 0.28, head_width=0.035, head_length=0.08, color="#d62728", linewidth=1.1)
    ax.text(1.32, 0.14, r"$\xi$", color="#d62728", fontsize=10)
    ax.text(0.89, 0.48, r"$s$", color="#d62728", fontsize=10)

    ax.text(0.35, -0.23, r"trigonometric edge basis: $\Psi_b(s)$", ha="center", va="top", fontsize=9)
    ax.text(2.05, -0.23, r"split-linear edge basis: $\Lambda_b(s)$", ha="center", va="top", fontsize=9)

    ax.set_xlim(-0.75, 3.35)
    ax.set_ylim(-0.62, 1.35)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _arc_points(radius: float, theta0: float, theta1: float, n: int = 80) -> np.ndarray:
    theta = np.linspace(theta0, theta1, n)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])


def _polar(radius: float, theta: float) -> np.ndarray:
    return np.array([radius * np.cos(theta), radius * np.sin(theta)])


def draw_transition6_structural_mesh() -> None:
    out_pdf = ROOT / "output" / "transition_element" / "transition6_structural_mesh.pdf"
    out_png = ROOT / "output" / "transition_element" / "transition6_structural_mesh.png"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    theta0 = 0.0
    theta1 = 0.5 * np.pi
    thetam = 0.5 * (theta0 + theta1)
    angles = [theta0, thetam, theta1]
    radii = [0.70, 1.18]

    fig, ax = plt.subplots(figsize=(10.8, 4.6))
    ax.set_aspect("equal")
    ax.set_axis_off()

    # Physical mesh: exact circular trig edge on the left, two straight Q4 edges on the right.
    trig_inner = _arc_points(radii[0], theta0, theta1)
    trig_outer = _arc_points(radii[1], theta0, theta1)
    trig_poly = np.vstack([trig_inner, trig_outer[::-1], trig_inner[0]])
    ax.fill(trig_poly[:, 0], trig_poly[:, 1], facecolor="#f2f2f2", edgecolor="none", zorder=0)
    ax.plot(trig_inner[:, 0], trig_inner[:, 1], color="#222222", linewidth=1.35)
    ax.plot(trig_outer[:, 0], trig_outer[:, 1], color="#222222", linewidth=1.35)
    for th in [theta0, theta1]:
        pts = np.vstack([_polar(radii[0], th), _polar(radii[1], th)])
        ax.plot(pts[:, 0], pts[:, 1], color="#222222", linewidth=1.35)
    mid = np.vstack([_polar(radii[0], thetam), _polar(radii[1], thetam)])
    ax.plot(mid[:, 0], mid[:, 1], color="#999999", linestyle="--", linewidth=0.9)

    trans_inner = _arc_points(radii[1], theta0, theta1)
    split_end_0 = np.array([2.02, 0.0])
    split_mid = np.array([2.02, 2.02])
    split_end_1 = np.array([0.0, 2.02])
    trans_outer_lower = np.vstack([split_end_0, split_mid])
    trans_outer_upper = np.vstack([split_mid, split_end_1])
    trans_poly = np.vstack([trans_inner, trans_outer_upper[::-1], trans_outer_lower[::-1], trans_inner[0]])
    ax.fill(trans_poly[:, 0], trans_poly[:, 1], facecolor="#fff4e6", edgecolor="none", zorder=0)
    ax.plot(trans_inner[:, 0], trans_inner[:, 1], color="#1f77b4", linewidth=2.0)
    ax.plot(trans_outer_lower[:, 0], trans_outer_lower[:, 1], color="#d62728", linewidth=2.0)
    ax.plot(trans_outer_upper[:, 0], trans_outer_upper[:, 1], color="#d62728", linewidth=2.0)
    side_0 = np.vstack([_polar(radii[1], theta0), split_end_0])
    side_1 = np.vstack([_polar(radii[1], theta1), split_end_1])
    ax.plot(side_0[:, 0], side_0[:, 1], color="#222222", linewidth=1.15)
    ax.plot(side_1[:, 0], side_1[:, 1], color="#222222", linewidth=1.15)
    pts = np.vstack([_polar(radii[1], thetam), split_mid])
    ax.plot(pts[:, 0], pts[:, 1], color="#999999", linestyle="--", linewidth=0.9)

    outer_right_0 = np.array([2.68, 0.0])
    outer_right_1 = np.array([2.68, 2.02])
    outer_top_0 = np.array([2.02, 2.68])
    outer_top_1 = np.array([0.0, 2.68])
    q4_lower = np.vstack(
        [
            split_end_0,
            outer_right_0,
            outer_right_1,
            split_mid,
            split_end_0,
        ]
    )
    q4_upper = np.vstack(
        [
            split_mid,
            outer_top_0,
            outer_top_1,
            split_end_1,
            split_mid,
        ]
    )
    for q4 in [q4_lower, q4_upper]:
        ax.fill(q4[:, 0], q4[:, 1], facecolor="#ffffff", edgecolor="#666666", linewidth=1.1, zorder=0)

    trig_edge_nodes = np.array([_polar(radii[1], th) for th in angles])
    split_nodes = np.array([split_end_0, split_mid, split_end_1])
    q4_outer_nodes = np.array([outer_right_0, outer_right_1, outer_top_0, outer_top_1])
    inner_nodes = np.array([_polar(radii[0], th) for th in angles])

    ax.scatter(inner_nodes[:, 0], inner_nodes[:, 1], s=38, facecolor="white", edgecolor="#222222", linewidth=1.1, zorder=4)
    ax.scatter(trig_edge_nodes[:, 0], trig_edge_nodes[:, 1], s=48, facecolor="white", edgecolor="#222222", linewidth=1.3, zorder=5)
    ax.scatter(split_nodes[:, 0], split_nodes[:, 1], s=54, facecolor="#222222", edgecolor="#222222", linewidth=1.3, zorder=5)
    ax.scatter(q4_outer_nodes[:, 0], q4_outer_nodes[:, 1], s=38, facecolor="white", edgecolor="#666666", linewidth=1.1, zorder=4)

    label_offsets = [(-0.08, -0.07), (-0.08, 0.02), (-0.08, 0.08)]
    for number, point, offset in zip([1, 2, 3], trig_edge_nodes, label_offsets):
        ax.text(point[0] + offset[0], point[1] + offset[1], str(number), ha="right", va="center", fontsize=8)
    for number, point, offset in zip([4, 5, 6], split_nodes, [(0.05, -0.08), (0.06, 0.01), (-0.07, 0.04)]):
        ax.text(point[0] + offset[0], point[1] + offset[1], str(number), ha="left", va="center", fontsize=8)

    ax.text(1.00, 2.36, "Q4-2", ha="center", va="center", fontsize=9, color="#555555")
    ax.text(2.35, 1.00, "Q4-1", ha="center", va="center", fontsize=9, color="#555555")
    ax.text(1.08, -0.30, r"physical mesh: $4$-$5$ and $5$-$6$ are straight Q4 edges", ha="center", fontsize=9)

    # Mapping arrow from physical mesh to reference layout.
    arrow = FancyArrowPatch(
        (2.95, 1.95),
        (4.10, 1.95),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=1.5,
        color="#3366cc",
    )
    ax.add_patch(arrow)
    ax.text(3.48, 2.18, "Mapping", ha="center", va="bottom", fontsize=10)

    # Reference layout on the right.
    x0, y0 = 4.35, 0.45
    w, h = 1.15, 2.10
    ref_nodes = {
        1: (x0, y0),
        2: (x0, y0 + 0.5 * h),
        3: (x0, y0 + h),
        4: (x0 + w, y0),
        5: (x0 + w, y0 + 0.5 * h),
        6: (x0 + w, y0 + h),
    }
    ax.plot([x0, x0 + w, x0 + w, x0, x0], [y0, y0, y0 + h, y0 + h, y0], color="#222222", linewidth=1.1)
    ax.plot([x0, x0 + w], [y0 + 0.5 * h, y0 + 0.5 * h], color="#999999", linestyle="--", linewidth=0.9)
    for node, (x, y) in ref_nodes.items():
        ax.scatter([x], [y], s=34, facecolor="#222222", edgecolor="#222222", zorder=5)
        dx = -0.09 if node in (1, 2, 3) else 0.09
        ha = "right" if node in (1, 2, 3) else "left"
        ax.text(x + dx, y, str(node), ha=ha, va="center", fontsize=8)

    # Local axes in physical and reference views.
    p_axis = trig_edge_nodes[0] + np.array([0.12, 0.12])
    ax.arrow(p_axis[0], p_axis[1], 0.33, 0.0, head_width=0.035, head_length=0.07, color="#d62728", linewidth=1.1)
    ax.arrow(p_axis[0], p_axis[1], -0.13, 0.31, head_width=0.035, head_length=0.07, color="#d62728", linewidth=1.1)
    ax.text(p_axis[0] + 0.37, p_axis[1] - 0.04, r"$r$", color="#d62728", fontsize=10)
    ax.text(p_axis[0] - 0.18, p_axis[1] + 0.35, r"$s$", color="#d62728", fontsize=10)

    r_axis = np.array([x0 + 0.18, y0 + 0.22])
    ax.arrow(r_axis[0], r_axis[1], 0.33, 0.0, head_width=0.035, head_length=0.07, color="#d62728", linewidth=1.1)
    ax.arrow(r_axis[0], r_axis[1], 0.0, 0.33, head_width=0.035, head_length=0.07, color="#d62728", linewidth=1.1)
    ax.text(r_axis[0] + 0.37, r_axis[1] - 0.04, r"$r$", color="#d62728", fontsize=10)
    ax.text(r_axis[0] - 0.07, r_axis[1] + 0.37, r"$s$", color="#d62728", fontsize=10)
    ax.text(x0 + 0.5 * w, -0.30, "reference layout", ha="center", fontsize=9)

    ax.set_xlim(-0.10, 5.80)
    ax.set_ylim(-0.45, 2.85)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_affine_flow()
    draw_transition6()
    draw_transition6_structural_mesh()
