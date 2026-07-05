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


def draw_axes(ax) -> None:
    origin = np.array([-0.68, -0.38])
    ax.annotate("", xy=origin + [0.43, 0.0], xytext=origin, arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    ax.annotate("", xy=origin + [0.0, 0.43], xytext=origin, arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    ax.text(origin[0] + 0.47, origin[1] - 0.05, r"$\mathbf{i}_x,x$", fontsize=10)
    ax.text(origin[0] - 0.12, origin[1] + 0.47, r"$\mathbf{i}_y,y$", fontsize=10)


def draw_transition6() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    radius = 1.35
    nodes = {
        1: point(radius, 0.0),
        2: point(radius, 45.0),
        3: point(radius, 90.0),
        4: np.array([1.35, 1.35]),
        5: np.array([1.35, 0.675]),
        6: np.array([0.675, 1.35]),
    }

    fig, ax = plt.subplots(figsize=(6.3, 5.0))
    ax.set_aspect("equal")
    ax.axis("off")

    curved = arc(radius, 0.0, 90.0)
    ax.plot(curved[:, 0], curved[:, 1], color="black", lw=0.95)
    ax.plot([nodes[3][0], nodes[6][0], nodes[4][0]], [nodes[3][1], nodes[6][1], nodes[4][1]], color="black", lw=0.95)
    ax.plot([nodes[1][0], nodes[5][0], nodes[4][0]], [nodes[1][1], nodes[5][1], nodes[4][1]], color="black", lw=0.95)

    for idx, xy in nodes.items():
        ax.plot(xy[0], xy[1], "o", ms=3.6, mfc="black", mec="black")
        offsets = {
            1: (-0.12, -0.10),
            2: (-0.14, 0.02),
            3: (-0.14, 0.00),
            4: (0.04, -0.02),
            5: (0.04, -0.02),
            6: (-0.04, 0.08),
        }
        dx, dy = offsets[idx]
        ax.text(xy[0] + dx, xy[1] + dy, str(idx), fontsize=11)

    # Local angular-like coordinate along the curved trigonometric side.
    s0 = point(1.17, 12.0)
    s1 = point(1.17, 23.0)
    ax.annotate("", xy=s1, xytext=s0, arrowprops=dict(arrowstyle="->", lw=1.05, color="red"))
    ax.text(s1[0] + 0.02, s1[1] - 0.03, r"$s$", fontsize=11, color="red")

    # Representative transition coordinate from the curved side to the split-linear side.
    xi_start = 0.58 * nodes[2] + 0.42 * nodes[5]
    xi_end = 0.18 * nodes[2] + 0.82 * nodes[4]
    ax.annotate("", xy=xi_end, xytext=xi_start, arrowprops=dict(arrowstyle="->", lw=1.05, color="red"))
    ax.text(0.54 * xi_start[0] + 0.46 * xi_end[0] - 0.03, 0.54 * xi_start[1] + 0.46 * xi_end[1] + 0.04, r"$\xi$", fontsize=11, color="red")

    draw_axes(ax)
    ax.set_xlim(-0.82, 1.58)
    ax.set_ylim(-0.52, 1.56)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"transition6_physical_concept.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_transition6()
