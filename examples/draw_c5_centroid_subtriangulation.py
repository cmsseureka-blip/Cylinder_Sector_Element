from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "transition_element"


def point(radius: float, angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    return np.array([radius * np.cos(angle), radius * np.sin(angle)], dtype=float)


def arc(radius: float, angle0: float, angle1: float, n: int = 120) -> np.ndarray:
    angles = np.linspace(np.deg2rad(angle0), np.deg2rad(angle1), n)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def polygon_centroid(points: np.ndarray) -> np.ndarray:
    x = points[:, 0]
    y = points[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = 0.5 * float(np.sum(cross))
    if abs(area) <= 1.0e-14:
        return np.mean(points, axis=0)
    cx = float(np.sum((x + np.roll(x, -1)) * cross) / (6.0 * area))
    cy = float(np.sum((y + np.roll(y, -1)) * cross) / (6.0 * area))
    return np.array([cx, cy], dtype=float)


def draw_axes(ax) -> None:
    origin = np.array([-0.66, -0.42])
    ax.annotate("", xy=origin + [0.42, 0.0], xytext=origin, arrowprops=dict(arrowstyle="-|>", lw=0.85, color="black"))
    ax.annotate("", xy=origin + [0.0, 0.42], xytext=origin, arrowprops=dict(arrowstyle="-|>", lw=0.85, color="black"))
    ax.text(origin[0] + 0.46, origin[1] - 0.045, r"$\mathbf{i}_x,x$", fontsize=9)
    ax.text(origin[0] - 0.12, origin[1] + 0.46, r"$\mathbf{i}_y,y$", fontsize=9)


def draw_c5_subtriangulation() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    radius = 1.35
    nodes = {
        1: np.array([radius, 0.0]),
        2: point(radius, 45.0),
        3: np.array([0.0, radius]),
        4: np.array([0.0, 1.95]),
        5: np.array([radius, 1.95]),
    }
    boundary = np.asarray([nodes[i] for i in (1, 2, 3, 4, 5)], dtype=float)
    g = polygon_centroid(boundary)

    fig, ax = plt.subplots(figsize=(5.2, 5.0), constrained_layout=True)
    ax.set_aspect("equal")
    ax.axis("off")

    tri_colors = ["#f4f7ff", "#eef6f1", "#fff6e8", "#f8eef7", "#eef5f7"]
    order = [1, 2, 3, 4, 5]
    for m, i in enumerate(order):
        j = order[(m + 1) % len(order)]
        tri = np.vstack([nodes[i], nodes[j], g])
        ax.fill(tri[:, 0], tri[:, 1], facecolor=tri_colors[m], edgecolor="none", zorder=0)

    curved = arc(radius, 0.0, 90.0)
    ax.plot(curved[:, 0], curved[:, 1], color="black", lw=0.95)
    straight = np.array([nodes[i] for i in (3, 4, 5, 1)])
    ax.plot(straight[:, 0], straight[:, 1], color="black", lw=0.95)

    for i in order:
        xy = nodes[i]
        ax.plot([xy[0], g[0]], [xy[1], g[1]], color="#666666", lw=0.75, ls="--", zorder=1)

    for idx, xy in nodes.items():
        ax.plot(xy[0], xy[1], "o", ms=3.7, mfc="black", mec="black", zorder=3)
        offsets = {
            1: (-0.14, -0.20),
            2: (-0.18, -0.02),
            3: (-0.20, -0.04),
            4: (-0.13, 0.08),
            5: (0.06, 0.08),
        }
        dx, dy = offsets[idx]
        ax.text(xy[0] + dx, xy[1] + dy, str(idx), fontsize=10)

    ax.plot(g[0], g[1], "o", ms=5.2, mfc="white", mec="#2f6fbd", mew=1.2, zorder=4)
    ax.text(g[0] + 0.045, g[1] + 0.02, r"$g$", fontsize=12, color="#2f6fbd")

    # Label the five subtriangles without crowding the plot.
    for m, i in enumerate(order):
        j = order[(m + 1) % len(order)]
        tri_center = (nodes[i] + nodes[j] + g) / 3.0
        ax.text(tri_center[0], tri_center[1], rf"$T_{m+1}$", fontsize=8.5, color="#555555", ha="center", va="center")

    # Boundary parameter on the curved side.
    s0 = point(1.14, 13.0)
    s1 = point(1.14, 25.0)
    ax.annotate("", xy=s1, xytext=s0, arrowprops=dict(arrowstyle="->", lw=1.0, color="red"))
    ax.text(s1[0] + 0.02, s1[1] + 0.01, r"$s$", color="red", fontsize=10)

    draw_axes(ax)
    ax.set_xlim(-0.82, 1.95)
    ax.set_ylim(-0.55, 2.52)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"cut_cell_c5_subtriangulation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_c5_subtriangulation()
