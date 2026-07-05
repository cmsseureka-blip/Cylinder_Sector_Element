from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.run_fig16_tool_jig_comparison import (  # noqa: E402
    MixedMesh,
    build_tool_jig_mesh,
    element_polygon,
)

OUT = ROOT / "output" / "fig16_tool_jig"


def element_counts(mesh: MixedMesh) -> tuple[int, int, int]:
    q4 = sum(1 for element in mesh.elements if element.kind == "Q4")
    c5 = sum(1 for element in mesh.elements if element.kind == "T5")
    return len(mesh.elements), q4, c5


def draw_exact_slot(ax) -> None:
    import numpy as np

    left_center = (5.0, 4.5)
    right_center = (20.0, 4.5)
    radius = 2.0
    theta_l = np.linspace(0.5 * np.pi, 1.5 * np.pi, 160)
    theta_r = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 160)
    ax.plot(
        left_center[0] + radius * np.cos(theta_l),
        left_center[1] + radius * np.sin(theta_l),
        color="#9c9c9c",
        lw=0.45,
        ls=(0, (3.0, 2.0)),
        zorder=1,
    )
    ax.plot(
        right_center[0] + radius * np.cos(theta_r),
        right_center[1] + radius * np.sin(theta_r),
        color="#9c9c9c",
        lw=0.45,
        ls=(0, (3.0, 2.0)),
        zorder=1,
    )
    ax.plot([5.0, 20.0], [6.5, 6.5], color="#9c9c9c", lw=0.45, ls=(0, (3.0, 2.0)), zorder=1)
    ax.plot([5.0, 20.0], [2.5, 2.5], color="#9c9c9c", lw=0.45, ls=(0, (3.0, 2.0)), zorder=1)


def draw_mesh(ax, mesh: MixedMesh, panel: str, title: str) -> None:
    for element in mesh.elements:
        polygon = element_polygon(mesh, element)
        if element.kind == "T5":
            face = "#d9ecff"
            edge = "#2b6cb0"
            lw = 0.55
        else:
            face = "#ffffff"
            edge = "#5f5f5f"
            lw = 0.42
        ax.add_patch(Polygon(polygon, closed=True, facecolor=face, edgecolor=edge, lw=lw, zorder=2))

    draw_exact_slot(ax)
    total, q4, c5 = element_counts(mesh)
    dofs = 2 * len(mesh.nodes)
    ax.text(0.02, 0.98, panel, transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.text(0.5, -0.075, f"{total} elems., {dofs} DOFs  ({q4} Q4 + {c5} C5)", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.5)
    ax.set_title(title, fontsize=9, pad=4)
    ax.set_aspect("equal")
    ax.set_xlim(-0.4, 25.4)
    ax.set_ylim(-0.35, 9.35)
    ax.axis("off")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Use a 256-element coarse level, close to the literature-style 2D
    # coarse mesh.  The cap radial multiplier is kept at 1 here so that the
    # straight-slot pitch and cap arc pitch have comparable representative
    # lengths instead of making the middle strip visually over-refined.
    q4_mesh = build_tool_jig_mesh("all_q4", 4, cap_radial_layers_multiplier=1.0)
    c5_mesh = build_tool_jig_mesh("hybrid", 4, cap_radial_layers_multiplier=1.0)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.65), constrained_layout=True)
    draw_mesh(axes[0], q4_mesh, "(a)", "swept Q4 coarse mesh")
    draw_mesh(axes[1], c5_mesh, "(b)", "Q4 + local C5 coarse mesh")

    for ext in (".png", ".pdf"):
        fig.savefig(OUT / f"fig16_tool_jig_2d_coarse_main{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
