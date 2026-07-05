from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "transition_element"


def arc_points(radius: float, a0: float, a1: float, n: int = 120) -> np.ndarray:
    angles = np.linspace(np.deg2rad(a0), np.deg2rad(a1), n)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def point(radius: float, angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    return np.array([radius * np.cos(a), radius * np.sin(a)], dtype=float)


def draw_global_axes(ax) -> None:
    origin = np.array([-0.62, -0.72])
    ax.annotate("", xy=origin + [0.44, 0.0], xytext=origin, arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    ax.annotate("", xy=origin + [0.0, 0.44], xytext=origin, arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    ax.text(origin[0] + 0.48, origin[1] - 0.05, r"$\mathbf{i}_x,x$", fontsize=9)
    ax.text(origin[0] - 0.12, origin[1] + 0.48, r"$\mathbf{i}_y,y$", fontsize=9)


def draw_physical(ax) -> None:
    radius = 1.15
    nodes = {
        1: point(radius, 0.0),
        2: point(radius, 47.0),
        3: point(radius, 90.0),
        4: np.array([0.0, 1.72]),
        5: np.array([1.72, 1.72]),
        6: np.array([0.86, 1.72]),
    }
    curve = arc_points(radius, 0.0, 90.0)
    ax.plot(curve[:, 0], curve[:, 1], color="black", lw=0.95)
    ax.plot([nodes[3][0], nodes[4][0], nodes[5][0], nodes[1][0]], [nodes[3][1], nodes[4][1], nodes[5][1], nodes[1][1]], color="black", lw=0.95)
    ax.plot(nodes[6][0], nodes[6][1], "o", ms=3.3, mfc="black", mec="black")

    for idx in (1, 2, 3, 4, 5):
        xy = nodes[idx]
        ax.plot(xy[0], xy[1], "o", ms=3.3, mfc="black", mec="black")

    offsets = {
        1: (-0.04, -0.20),
        2: (-0.15, -0.10),
        3: (-0.17, -0.04),
        4: (-0.14, 0.07),
        5: (0.06, 0.07),
        6: (-0.03, 0.09),
    }
    for idx in (1, 2, 3, 4, 5, 6):
        xy = nodes[idx]
        dx, dy = offsets[idx]
        label = f"({idx})" if idx == 6 else str(idx)
        ax.text(xy[0] + dx, xy[1] + dy, label, fontsize=10)

    # Local directions in the physical cell.
    s0 = point(0.93, 20.0)
    s1 = point(0.93, 34.0)
    ax.annotate("", xy=s1, xytext=s0, arrowprops=dict(arrowstyle="->", lw=1.05, color="red"))
    ax.text(s1[0] - 0.03, s1[1] + 0.05, r"$s$", color="red", fontsize=11)

    r0 = 0.68 * nodes[1] + 0.32 * nodes[5]
    r1 = 0.42 * nodes[1] + 0.58 * nodes[5]
    ax.annotate("", xy=r1, xytext=r0, arrowprops=dict(arrowstyle="->", lw=1.05, color="red"))
    ax.text(r1[0] + 0.02, r1[1] + 0.02, r"$r$", color="red", fontsize=11)

    ax.text(-0.45, 1.9, "(a)", fontsize=10)
    draw_global_axes(ax)
    ax.set_aspect("equal")
    ax.set_xlim(-0.78, 2.0)
    ax.set_ylim(-0.85, 2.08)
    ax.axis("off")


def draw_natural(ax) -> None:
    x0, y0 = 0.0, 0.0
    w, h = 1.15, 1.15
    rect = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h], [x0, y0]])
    ax.plot(rect[:, 0], rect[:, 1], color="black", lw=0.95)

    nodes = {
        1: (x0, y0),
        2: (x0, y0 + 0.5 * h),
        3: (x0, y0 + h),
        5: (x0 + w, y0),
        6: (x0 + w, y0 + 0.5 * h),
        4: (x0 + w, y0 + h),
    }
    for idx, xy in nodes.items():
        ax.plot(*xy, "o", ms=3.3, mfc="black", mec="black")

    label_offsets = {
        1: (-0.12, -0.03),
        2: (-0.12, -0.02),
        3: (-0.12, 0.02),
        4: (-0.10, 0.07),
        5: (0.05, 0.04),
        6: (-0.20, 0.01),
    }
    for idx, xy in nodes.items():
        dx, dy = label_offsets[idx]
        label = f"({idx})" if idx == 6 else str(idx)
        ax.text(xy[0] + dx, xy[1] + dy, label, fontsize=10)

    # Local axes.
    origin = np.array([x0, y0])
    ax.annotate("", xy=origin + [0.38, 0.0], xytext=origin, arrowprops=dict(arrowstyle="->", lw=1.0, color="red"))
    ax.annotate("", xy=origin + [0.0, 0.38], xytext=origin, arrowprops=dict(arrowstyle="->", lw=1.0, color="red"))
    ax.text(origin[0] + 0.41, origin[1] - 0.04, r"$r$", color="red", fontsize=11)
    ax.text(origin[0] - 0.05, origin[1] + 0.41, r"$s$", color="red", fontsize=11)

    # Dimension marks.
    ydim = y0 - 0.12
    ax.plot([x0, x0 + w], [ydim, ydim], color="black", lw=0.8)
    ax.plot([x0, x0], [ydim - 0.04, ydim + 0.04], color="black", lw=0.8)
    ax.plot([x0 + w, x0 + w], [ydim - 0.04, ydim + 0.04], color="black", lw=0.8)
    ax.text(x0 + 0.5 * w - 0.06, ydim - 0.13, "1.0", fontsize=9)

    xdim = x0 + w + 0.13
    ax.plot([xdim, xdim], [y0, y0 + h], color="black", lw=0.8)
    for yy in (y0, y0 + 0.5 * h, y0 + h):
        ax.plot([xdim - 0.04, xdim + 0.04], [yy, yy], color="black", lw=0.8)
    ax.text(xdim + 0.06, y0 + 0.25 * h - 0.04, "0.5", rotation=90, fontsize=9)
    ax.text(xdim + 0.06, y0 + 0.75 * h - 0.04, "0.5", rotation=90, fontsize=9)

    ax.text(x0 - 0.25, y0 + h + 0.28, "(b)", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-0.25, 1.55)
    ax.set_ylim(-0.34, 1.52)
    ax.axis("off")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.4, 3.7), gridspec_kw={"width_ratios": [1.2, 0.9]})
    draw_physical(ax0)
    draw_natural(ax1)

    # Mapping arrow between panels in figure coordinates.
    ax0.annotate(
        "Mapping",
        xy=(0.54, 0.66),
        xycoords=fig.transFigure,
        xytext=(0.43, 0.75),
        textcoords=fig.transFigure,
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.25", lw=0.95, color="#2f6fbd"),
        ha="center",
        va="center",
        fontsize=9,
        color="black",
    )

    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.96, wspace=0.08)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"mapped_boundary_cell_c5c6.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
