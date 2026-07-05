from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "transition_element"


def arc_points(center, radius, a0, a1, n=80):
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
    p0 = point_on_arc(center, radius * 0.94, 263)
    p1 = point_on_arc(center, radius * 0.94, 246)
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="->", lw=1.2, color="red"))
    label = point_on_arc(center, radius * 0.88, 253)
    ax.text(label[0] + 0.02, label[1] - 0.02, r"$s$", color="red", fontsize=10)


def draw_xi_guides(ax, guides):
    for start, end in guides:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="->", lw=0.85, color="#2f6fbd", linestyle="--", alpha=0.9),
        )
    if guides:
        start, end = guides[len(guides) // 2]
        mid = 0.54 * np.asarray(start) + 0.46 * np.asarray(end)
        ax.text(mid[0] + 0.03, mid[1] + 0.03, r"$\xi$", color="#2f6fbd", fontsize=10)


def draw_global_axes(ax):
    x0, y0 = -0.58, -0.42
    ax.annotate("", xy=(x0 + 0.42, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    ax.annotate("", xy=(x0, y0 + 0.42), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    ax.text(x0 + 0.46, y0 - 0.04, r"$\mathbf{i}_x,x$", fontsize=8)
    ax.text(x0 - 0.10, y0 + 0.45, r"$\mathbf{i}_y,y$", fontsize=8)


def draw_panel(ax, title, nodes, edge_paths, xi_guides):
    center = np.array([1.35, 1.35])
    radius = 1.35
    curve = arc_points(center, radius, 270, 180)
    ax.plot(curve[:, 0], curve[:, 1], color="black", lw=1.05)

    for path in edge_paths:
        pts = np.array([nodes[i] for i in path])
        ax.plot(pts[:, 0], pts[:, 1], color="black", lw=1.05)

    draw_xi_guides(ax, xi_guides)
    draw_s_arrow(ax, center, radius)

    for i, (x, y) in nodes.items():
        ax.plot(x, y, "o", ms=3.4, mfc="black", mec="black")
        if i == 1:
            dx, dy = -0.12, -0.20
        elif i == 2:
            dx, dy = 0.05, 0.03
        elif i == 3:
            dx, dy = -0.20, 0.08
        else:
            dx, dy = 0.05, 0.06
        ax.text(x + dx, y + dy, str(i), fontsize=9)

    draw_global_axes(ax)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-0.72, 1.72)
    ax.set_ylim(-0.55, 1.62)
    ax.axis("off")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    base = {
        1: np.array([1.35, 0.00]),
        2: np.array([0.395, 0.395]),
        3: np.array([0.00, 1.35]),
    }
    t4 = {
        **base,
        4: np.array([1.35, 1.35]),
    }
    t5 = {
        **base,
        4: np.array([1.55, 0.00]),
        5: np.array([1.55, 1.35]),
    }
    t6 = {
        **base,
        4: np.array([1.55, 0.00]),
        5: np.array([1.55, 0.675]),
        6: np.array([1.55, 1.35]),
    }

    t5_mid = 0.5 * (t5[4] + t5[5])

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), constrained_layout=True)
    draw_panel(axes[0], "T4", t4, [(1, 4, 3)], [(t4[1], t4[4]), (t4[2], t4[4]), (t4[3], t4[4])])
    draw_panel(axes[1], "T5", t5, [(1, 4, 5, 3)], [(t5[1], t5[4]), (t5[2], t5_mid), (t5[3], t5[5])])
    draw_panel(axes[2], "T6", t6, [(1, 4, 5, 6, 3)], [(t6[1], t6[4]), (t6[2], t6[5]), (t6[3], t6[6])])

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"transition_cell_topologies_t456.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
