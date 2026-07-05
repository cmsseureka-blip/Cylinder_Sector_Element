from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "transition_element"


def arc_points(center, radius, a0, a1, n=120):
    angles = np.linspace(np.deg2rad(a0), np.deg2rad(a1), n)
    return np.column_stack(
        [
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles),
        ]
    )


def point_on_arc(center, radius, angle_deg):
    angle = np.deg2rad(angle_deg)
    return np.array([center[0] + radius * np.cos(angle), center[1] + radius * np.sin(angle)])


def draw_s_arrow(ax, center, radius):
    p0 = point_on_arc(center, radius * 0.94, 12)
    p1 = point_on_arc(center, radius * 0.94, 24)
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="->", lw=1.2, color="red"))
    label = point_on_arc(center, radius * 0.88, 18)
    ax.text(label[0] + 0.02, label[1] + 0.01, r"$s$", color="red", fontsize=11)


def draw_trim_guides(ax, guides):
    for start, end in guides:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="->", lw=0.85, color="#2f6fbd", linestyle="--", alpha=0.9),
        )


def draw_global_axes(ax):
    x0, y0 = -0.72, -0.44
    ax.annotate("", xy=(x0 + 0.45, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    ax.annotate("", xy=(x0, y0 + 0.45), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    ax.text(x0 + 0.49, y0 - 0.04, r"$\mathbf{i}_x,x$", fontsize=9)
    ax.text(x0 - 0.12, y0 + 0.48, r"$\mathbf{i}_y,y$", fontsize=9)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    radius = 1.35
    center = np.array([0.0, 0.0])
    nodes = {
        1: np.array([radius, 0.0]),
        2: np.array([radius * np.cos(np.deg2rad(45)), radius * np.sin(np.deg2rad(45))]),
        3: np.array([0.0, radius]),
        4: np.array([0.0, 1.95]),
        5: np.array([radius, 1.95]),
    }
    curve = arc_points(center, radius, 0, 90)

    fig, ax = plt.subplots(figsize=(4.2, 4.2), constrained_layout=True)
    ax.plot(curve[:, 0], curve[:, 1], color="black", lw=1.05)
    straight = np.array([nodes[i] for i in (3, 4, 5, 1)])
    ax.plot(straight[:, 0], straight[:, 1], color="black", lw=1.05)

    top_mid = 0.5 * (nodes[4] + nodes[5])
    draw_trim_guides(ax, [(nodes[1], nodes[5]), (nodes[2], top_mid), (nodes[3], nodes[4])])
    draw_s_arrow(ax, center, radius)

    for i, (x, y) in nodes.items():
        ax.plot(x, y, "o", ms=3.7, mfc="black", mec="black")
        offsets = {
            1: (-0.14, -0.20),
            2: (-0.18, -0.02),
            3: (-0.20, -0.04),
            4: (-0.13, 0.08),
            5: (0.06, 0.08),
        }
        dx, dy = offsets[i]
        ax.text(x + dx, y + dy, str(i), fontsize=10)

    draw_global_axes(ax)
    ax.set_aspect("equal")
    ax.set_xlim(-0.82, 1.95)
    ax.set_ylim(-0.55, 2.52)
    ax.axis("off")

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"cut_cell_c5_topology.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
