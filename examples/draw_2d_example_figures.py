from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "trig2d_examples"


def polar(radius: float, theta: float) -> np.ndarray:
    return np.array([radius * np.cos(theta), radius * np.sin(theta)])


def arc(radius: float, theta0: float, theta1: float, n: int = 100) -> np.ndarray:
    theta = np.linspace(theta0, theta1, n)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])


def setup_ax(ax, xlim=(-0.1, 2.35), ylim=(-0.25, 2.35)) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_sector(ax, ri: float, ro: float, theta0: float, theta1: float, **kwargs) -> None:
    ax.plot(*arc(ri, theta0, theta1).T, **kwargs)
    ax.plot(*arc(ro, theta0, theta1).T, **kwargs)
    for th in (theta0, theta1):
        pts = np.vstack([polar(ri, th), polar(ro, th)])
        ax.plot(pts[:, 0], pts[:, 1], **kwargs)


def draw_single_element_diagnostic() -> None:
    ri, ro = 0.62, 1.22
    theta0, theta1 = 0.0, 0.5 * np.pi
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    setup_ax(ax)

    sector = np.vstack([arc(ri, theta0, theta1), arc(ro, theta1, theta0), polar(ri, theta0)])
    ax.fill(sector[:, 0], sector[:, 1], facecolor="#f6f6f6", edgecolor="none")
    draw_sector(ax, ri, ro, theta0, theta1, color="#222222", linewidth=1.1)
    ax.plot(*np.vstack([polar(ri, 0.25 * np.pi), polar(ro, 0.25 * np.pi)]).T, color="#777777", linewidth=0.9)

    nodes = np.array([polar(r, th) for th in (theta0, 0.25 * np.pi, theta1) for r in (ri, ro)])
    ax.scatter(nodes[:, 0], nodes[:, 1], s=32, facecolor="white", edgecolor="#222222", linewidth=1.0, zorder=5)
    for idx, pt in enumerate(nodes, start=1):
        ax.text(pt[0] + 0.04, pt[1] + 0.04, str(idx), fontsize=8)

    sample_pts = []
    for r in np.linspace(0.18, 0.82, 4):
        R = ri + (ro - ri) * r
        for s in np.linspace(0.18, 0.82, 4):
            sample_pts.append(polar(R, theta0 + (theta1 - theta0) * s))
    sample_pts = np.array(sample_pts)
    ax.scatter(sample_pts[:, 0], sample_pts[:, 1], s=8, color="#888888", alpha=0.55, zorder=4)

    ax.arrow(1.54, 0.22, 0.32, 0.0, head_width=0.035, head_length=0.055, color="#3366cc", linewidth=1.1)
    ax.text(1.92, 0.22, "translation", va="center", fontsize=8, color="#3366cc")

    rot = Arc((0.0, 0.0), 1.05, 1.05, angle=0.0, theta1=18, theta2=70, color="#cc3333", linewidth=1.2)
    ax.add_patch(rot)
    ax.arrow(0.36, 0.43, -0.01, 0.02, head_width=0.035, head_length=0.04, color="#cc3333")
    ax.text(0.42, 0.60, "rigid rotation", fontsize=8, color="#cc3333")

    ax.arrow(1.40, 1.10, 0.25, 0.12, head_width=0.035, head_length=0.055, color="#2a8c59", linewidth=1.1)
    ax.arrow(1.40, 1.10, 0.10, 0.25, head_width=0.035, head_length=0.055, color="#2a8c59", linewidth=1.1)
    ax.text(1.62, 1.38, "constant-strain patch", fontsize=8, color="#2a8c59")

    ax.text(0.66, -0.16, "single trig6 element", ha="center", fontsize=9)
    ax.text(1.70, 1.80, "sampled natural domain\nand prescribed modes", ha="center", fontsize=9)
    save(fig, "single_element_diagnostic")


def linear2_basis(s: np.ndarray) -> np.ndarray:
    return np.column_stack([1.0 - s, s])


def p2_basis(s: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            2.0 * (s - 0.5) * (s - 1.0),
            4.0 * s * (1.0 - s),
            2.0 * s * (s - 0.5),
        ]
    )


def trig_basis(s: np.ndarray, phi: float) -> np.ndarray:
    eta = phi * (s - 0.5)
    return np.column_stack(
        [
            0.5
            * (
                np.sin(eta / 2.0) ** 2 / np.sin(phi / 4.0) ** 2
                - np.sin(eta) / np.sin(phi / 2.0)
            ),
            1.0 - np.sin(eta / 2.0) ** 2 / np.sin(phi / 4.0) ** 2,
            0.5
            * (
                np.sin(eta / 2.0) ** 2 / np.sin(phi / 4.0) ** 2
                + np.sin(eta) / np.sin(phi / 2.0)
            ),
        ]
    )


def draw_basis_ablation_geometry() -> None:
    phi = 0.5 * np.pi
    ri, ro = 0.62, 1.24
    s = np.linspace(0.0, 1.0, 200)
    theta = phi * s
    exact_outer = np.column_stack([ro * np.cos(theta), ro * np.sin(theta)])
    exact_inner = np.column_stack([ri * np.cos(theta), ri * np.sin(theta)])
    theta_nodes = phi * np.array([0.0, 0.5, 1.0])
    node_outer = np.column_stack([ro * np.cos(theta_nodes), ro * np.sin(theta_nodes)])
    node_inner = np.column_stack([ri * np.cos(theta_nodes), ri * np.sin(theta_nodes)])

    cases = [
        ("linear two-node", linear2_basis(s), node_outer[[0, 2]], node_inner[[0, 2]]),
        ("quadratic P2", p2_basis(s), node_outer, node_inner),
        ("trigonometric", trig_basis(s, phi), node_outer, node_inner),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    for ax, (title, basis, outer_nodes, inner_nodes) in zip(axes, cases):
        setup_ax(ax, xlim=(-0.08, 1.36), ylim=(-0.10, 1.36))
        outer = basis @ outer_nodes
        inner = basis @ inner_nodes
        ax.plot(exact_outer[:, 0], exact_outer[:, 1], color="#999999", linestyle="--", linewidth=1.0)
        ax.plot(exact_inner[:, 0], exact_inner[:, 1], color="#999999", linestyle="--", linewidth=1.0)
        ax.plot(outer[:, 0], outer[:, 1], color="#222222", linewidth=1.4)
        ax.plot(inner[:, 0], inner[:, 1], color="#222222", linewidth=1.4)
        for i in range(len(outer_nodes)):
            pts = np.vstack([inner_nodes[i], outer_nodes[i]])
            ax.plot(pts[:, 0], pts[:, 1], color="#222222", linewidth=0.9)
        ax.scatter(outer_nodes[:, 0], outer_nodes[:, 1], s=25, color="#222222", zorder=5)
        ax.scatter(inner_nodes[:, 0], inner_nodes[:, 1], s=25, color="#222222", zorder=5)
        ax.text(0.62, -0.07, title, ha="center", fontsize=9)
    axes[0].text(0.10, 1.24, "dashed: exact circle", fontsize=8, color="#777777")
    save(fig, "angular_basis_ablation_geometry")


def draw_transition_node_coupling() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    setup_ax(ax, xlim=(-0.05, 2.55), ylim=(-0.15, 2.35))

    trig_nodes = np.array(
        [
            [0.72, 0.0],
            [0.72 / np.sqrt(2.0), 0.72 / np.sqrt(2.0)],
            [0.0, 0.72],
        ]
    )
    split_nodes = np.array([[1.52, 0.0], [1.52, 1.52], [0.0, 1.52]])
    q4_right = np.array([[2.25, 0.0], [2.25, 1.52]])
    q4_top = np.array([[1.52, 2.20], [0.0, 2.20]])

    trans_poly = np.vstack([arc(0.72, 0, 0.5 * np.pi), split_nodes[2], split_nodes[1], split_nodes[0]])
    ax.add_patch(Polygon(trans_poly, closed=True, facecolor="#fff4e6", edgecolor="none", zorder=0))
    q4_1 = np.vstack([split_nodes[0], q4_right[0], q4_right[1], split_nodes[1]])
    q4_2 = np.vstack([split_nodes[1], q4_top[0], q4_top[1], split_nodes[2]])
    ax.add_patch(Polygon(q4_1, closed=True, facecolor="#f7f7f7", edgecolor="#666666", linewidth=1.0))
    ax.add_patch(Polygon(q4_2, closed=True, facecolor="#f7f7f7", edgecolor="#666666", linewidth=1.0))

    ax.plot(*arc(0.72, 0, 0.5 * np.pi).T, color="#1f77b4", linewidth=2.0)
    ax.plot([split_nodes[0, 0], split_nodes[1, 0]], [split_nodes[0, 1], split_nodes[1, 1]], color="#d62728", linewidth=2.0)
    ax.plot([split_nodes[1, 0], split_nodes[2, 0]], [split_nodes[1, 1], split_nodes[2, 1]], color="#d62728", linewidth=2.0)
    ax.plot([trig_nodes[0, 0], split_nodes[0, 0]], [trig_nodes[0, 1], split_nodes[0, 1]], color="#222222", linewidth=1.0)
    ax.plot([trig_nodes[2, 0], split_nodes[2, 0]], [trig_nodes[2, 1], split_nodes[2, 1]], color="#222222", linewidth=1.0)
    ax.plot([trig_nodes[1, 0], split_nodes[1, 0]], [trig_nodes[1, 1], split_nodes[1, 1]], color="#999999", linestyle="--", linewidth=0.9)

    all_nodes = np.vstack([trig_nodes, split_nodes, q4_right, q4_top])
    ax.scatter(all_nodes[:, 0], all_nodes[:, 1], s=38, facecolor="white", edgecolor="#222222", linewidth=1.1, zorder=5)
    ax.scatter([split_nodes[1, 0]], [split_nodes[1, 1]], s=58, facecolor="#d62728", edgecolor="#222222", linewidth=1.0, zorder=6)
    labels = {
        1: trig_nodes[0],
        2: trig_nodes[1],
        3: trig_nodes[2],
        4: split_nodes[0],
        5: split_nodes[1],
        6: split_nodes[2],
        7: q4_right[0],
        8: q4_right[1],
        9: q4_top[0],
        10: q4_top[1],
    }
    for node, xy in labels.items():
        ax.text(xy[0] + 0.04, xy[1] + 0.035, str(node), fontsize=8)

    ax.text(0.78, 0.90, "T6", ha="center", fontsize=10)
    ax.text(1.92, 0.72, r"$Q4_1$", ha="center", fontsize=10)
    ax.text(0.90, 1.88, r"$Q4_2$", ha="center", fontsize=10)
    ax.text(1.78, 1.63, "shared node 5", fontsize=8, color="#d62728")
    ax.text(0.83, -0.09, "curved trig edge", ha="center", fontsize=8, color="#1f77b4")
    ax.text(1.68, 0.78, "split side", rotation=90, ha="center", fontsize=8, color="#d62728")
    save(fig, "transition_node_coupling")


def draw_q4_mesh_refinement() -> None:
    ri, ro = 0.62, 1.24
    theta0, theta1 = 0.0, 0.5 * np.pi
    divisions = [1, 2, 4]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0))
    for ax, n in zip(axes, divisions):
        setup_ax(ax, xlim=(-0.08, 1.34), ylim=(-0.10, 1.34))
        ax.plot(*arc(ri, theta0, theta1).T, color="#999999", linestyle="--", linewidth=0.9)
        ax.plot(*arc(ro, theta0, theta1).T, color="#999999", linestyle="--", linewidth=0.9)
        theta_lines = np.linspace(theta0, theta1, n + 1)
        radial_lines = np.linspace(ri, ro, 3)
        for R in radial_lines:
            pts = np.array([polar(R, th) for th in theta_lines])
            ax.plot(pts[:, 0], pts[:, 1], color="#222222", linewidth=1.0)
        for th in theta_lines:
            pts = np.array([polar(R, th) for R in radial_lines])
            ax.plot(pts[:, 0], pts[:, 1], color="#222222", linewidth=1.0)
        nodes = np.array([polar(R, th) for R in radial_lines for th in theta_lines])
        ax.scatter(nodes[:, 0], nodes[:, 1], s=16, color="#222222", zorder=5)
        ax.text(0.62, -0.08, rf"$N_\theta={n}$", ha="center", fontsize=9)
    axes[0].text(0.10, 1.22, "dashed: exact boundary", fontsize=8, color="#777777")
    save(fig, "q4_chord_mesh_refinement")


def main() -> None:
    draw_single_element_diagnostic()
    draw_basis_ablation_geometry()
    draw_transition_node_coupling()
    draw_q4_mesh_refinement()


if __name__ == "__main__":
    main()
