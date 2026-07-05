from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "trig_sector_candidate"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), constrained_layout=True)
    draw_ds4(axes[0])
    draw_as6(axes[1])
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")
    for ext in ("pdf", "png"):
        path = OUT / f"fig_ds4_as6_family.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"saved: {path}")


def draw_ds4(ax) -> None:
    center = np.array([0.0, 0.0])
    radius = 1.0
    angles = np.deg2rad([15.0, 60.0, 105.0])
    arc = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    t = np.linspace(angles[0], angles[-1], 120)
    curve = np.column_stack([radius * np.cos(t), radius * np.sin(t)])

    ax.plot([center[0], arc[0, 0]], [center[1], arc[0, 1]], color="#222222", lw=1.2)
    ax.plot([center[0], arc[-1, 0]], [center[1], arc[-1, 1]], color="#222222", lw=1.2)
    ax.plot(curve[:, 0], curve[:, 1], color="#1f77b4", lw=1.6)
    ax.fill(
        np.r_[center[0], curve[:, 0], center[0]],
        np.r_[center[1], curve[:, 1], center[1]],
        color="#d9ecff",
        alpha=0.75,
        zorder=-1,
    )

    nodes = np.vstack([center, arc])
    labels = ["1", "2", "3", "4"]
    draw_nodes(ax, nodes, labels)
    ax.text(0.48, 0.32, r"$r$", color="red", fontsize=12)
    ax.annotate("", xy=0.62 * arc[1], xytext=0.28 * arc[1], arrowprops=dict(arrowstyle="->", color="red", lw=1.0))
    ax.text(0.44, 0.82, r"$s$", color="red", fontsize=12)
    ax.annotate("", xy=curve[75], xytext=curve[58], arrowprops=dict(arrowstyle="->", color="red", lw=1.0))
    ax.set_title("DS4 disk-sector cell", fontsize=11)
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.05, 1.08)


def draw_as6(ax) -> None:
    radii = [0.55, 1.0]
    angles = np.deg2rad([15.0, 60.0, 105.0])
    curves = []
    for radius in radii:
        t = np.linspace(angles[0], angles[-1], 120)
        curves.append(np.column_stack([radius * np.cos(t), radius * np.sin(t)]))

    for curve in curves:
        ax.plot(curve[:, 0], curve[:, 1], color="#1f77b4", lw=1.4)
    for angle in [angles[0], angles[-1]]:
        points = np.array([[radii[0] * np.cos(angle), radii[0] * np.sin(angle)], [radii[1] * np.cos(angle), radii[1] * np.sin(angle)]])
        ax.plot(points[:, 0], points[:, 1], color="#222222", lw=1.2)
    for angle in [angles[1]]:
        points = np.array([[radii[0] * np.cos(angle), radii[0] * np.sin(angle)], [radii[1] * np.cos(angle), radii[1] * np.sin(angle)]])
        ax.plot(points[:, 0], points[:, 1], color="#999999", lw=0.9)

    outer = curves[1]
    inner = curves[0][::-1]
    poly = np.vstack([outer, inner])
    ax.fill(poly[:, 0], poly[:, 1], color="#eef6ff", alpha=0.8, zorder=-1)

    nodes = []
    for angle in angles:
        nodes.append([radii[0] * np.cos(angle), radii[0] * np.sin(angle)])
        nodes.append([radii[1] * np.cos(angle), radii[1] * np.sin(angle)])
    draw_nodes(ax, np.asarray(nodes), ["1", "2", "3", "4", "5", "6"])
    ax.text(0.70, 0.47, r"$r$", color="red", fontsize=12)
    ax.annotate("", xy=np.array([0.80, 0.47]), xytext=np.array([0.56, 0.33]), arrowprops=dict(arrowstyle="->", color="red", lw=1.0))
    ax.text(0.55, 0.92, r"$s$", color="red", fontsize=12)
    ax.annotate("", xy=curves[1][75], xytext=curves[1][58], arrowprops=dict(arrowstyle="->", color="red", lw=1.0))
    ax.set_title("AS6 annular-sector cell", fontsize=11)
    ax.set_xlim(0.0, 1.1)
    ax.set_ylim(0.0, 1.08)


def draw_nodes(ax, nodes: np.ndarray, labels: list[str]) -> None:
    ax.scatter(nodes[:, 0], nodes[:, 1], s=22, c="black", zorder=5)
    for node, label in zip(nodes, labels):
        ax.text(node[0] + 0.025, node[1] + 0.025, label, fontsize=9)


if __name__ == "__main__":
    main()
