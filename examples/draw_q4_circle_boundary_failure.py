from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(10.6, 2.9), constrained_layout=True)
    draw_chordal_boundary(axes[0], 4, "4 boundary nodes\nchordal Q4 hole")
    draw_chordal_boundary(axes[1], 6, "6 boundary nodes\nchordal Q4 hole")
    draw_chordal_boundary(axes[2], 8, "8 boundary nodes\ncoarse chordal Q4 hole")
    draw_curved_boundary(axes[3], "curved local cell\ncircular boundary")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-1.75, 1.75)
        ax.set_ylim(-1.75, 1.75)
        ax.axis("off")
    stem = OUT / "q4_circle_boundary_failure_4_vs_8_nodes"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    write_error_table(stem.with_suffix(".csv"))
    print(stem.with_suffix(".png"))


def draw_chordal_boundary(ax, n_nodes: int, title: str) -> None:
    theta = np.linspace(0.0, 2.0 * math.pi, n_nodes, endpoint=False)
    inner = np.column_stack([np.cos(theta), np.sin(theta)])
    outer = 1.55 * inner
    exact = np.column_stack([np.cos(np.linspace(0.0, 2.0 * math.pi, 300)), np.sin(np.linspace(0.0, 2.0 * math.pi, 300))])
    ax.plot(exact[:, 0], exact[:, 1], color="#111111", linewidth=1.0, linestyle="--", label="exact circle")
    for i in range(n_nodes):
        j = (i + 1) % n_nodes
        poly = np.vstack([inner[i], outer[i], outer[j], inner[j]])
        ax.fill(poly[:, 0], poly[:, 1], facecolor="#f6f6f6", edgecolor="#8f8f8f", linewidth=0.8)
    closed = np.vstack([inner, inner[0]])
    ax.plot(closed[:, 0], closed[:, 1], color="#2563eb", linewidth=1.8)
    ax.scatter(inner[:, 0], inner[:, 1], s=18, color="#2563eb", zorder=3)
    ax.set_title(f"{title}\narea error {area_error(n_nodes):.1f}%", fontsize=9)


def draw_curved_boundary(ax, title: str) -> None:
    theta_edges = np.linspace(0.0, 2.0 * math.pi, 5)
    exact_theta = np.linspace(0.0, 2.0 * math.pi, 300)
    exact = np.column_stack([np.cos(exact_theta), np.sin(exact_theta)])
    outer = 1.55 * np.column_stack([np.cos(exact_theta), np.sin(exact_theta)])
    ax.fill(outer[:, 0], outer[:, 1], facecolor="#fff4e8", edgecolor="none")
    ax.fill(exact[:, 0], exact[:, 1], facecolor="white", edgecolor="none", zorder=2)
    for theta in theta_edges[:-1]:
        ax.plot([math.cos(theta), 1.55 * math.cos(theta)], [math.sin(theta), 1.55 * math.sin(theta)], color="#c2410c", linewidth=0.8)
    ax.plot(exact[:, 0], exact[:, 1], color="#c2410c", linewidth=1.8)
    ax.plot(outer[:, 0], outer[:, 1], color="#c2410c", linewidth=1.0)
    node_theta = np.linspace(0.0, 2.0 * math.pi, 4, endpoint=False)
    ax.scatter(np.cos(node_theta), np.sin(node_theta), s=18, color="#c2410c", zorder=3)
    ax.set_title(f"{title}\narea error 0.0%", fontsize=9)


def area_error(n_nodes: int) -> float:
    polygon_area = 0.5 * n_nodes * math.sin(2.0 * math.pi / n_nodes)
    circle_area = math.pi
    return 100.0 * abs(circle_area - polygon_area) / circle_area


def write_error_table(path: Path) -> None:
    lines = ["boundary_nodes,area_error_percent"]
    for n_nodes in (4, 6, 8, 12, 16):
        lines.append(f"{n_nodes},{area_error(n_nodes):.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
