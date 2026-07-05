from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from run_fig16_tool_jig_comparison import (  # noqa: E402
    MixedMesh,
    build_tool_jig_mesh,
    element_polygon,
)


OUT = ROOT / "output" / "fig16_tool_jig"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meshes = {
        "all_q4": build_tool_jig_mesh("all_q4", 2),
        "hybrid_t5": build_tool_jig_mesh("hybrid", 2),
    }

    draw_overview(
        meshes["all_q4"],
        meshes["hybrid_t5"],
        OUT / "fig16_tool_jig_n2_connectivity_overview",
    )
    for name, mesh in meshes.items():
        draw_labeled_full(mesh, name, OUT / f"fig16_tool_jig_n2_{name}_labeled_full")
        draw_labeled_zoom(
            mesh,
            name,
            OUT / f"fig16_tool_jig_n2_{name}_left_cap_labeled",
            xlim=(-0.4, 7.1),
            ylim=(-0.4, 9.4),
            title_suffix="left cap",
        )
        draw_labeled_zoom(
            mesh,
            name,
            OUT / f"fig16_tool_jig_n2_{name}_right_cap_labeled",
            xlim=(17.9, 25.4),
            ylim=(-0.4, 9.4),
            title_suffix="right cap",
        )

    print("Fig. 16 tool-jig N=2 connectivity visualizations")
    print(OUT)


def draw_overview(q4_mesh: MixedMesh, hybrid_mesh: MixedMesh, stem: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13.8, 7.2), constrained_layout=True)
    for ax, mesh, title in [
        (axes[0], q4_mesh, "N=2 all-Q4 connectivity overview"),
        (axes[1], hybrid_mesh, "N=2 Q4 + T5 connectivity overview"),
    ]:
        draw_mesh(ax, mesh, label_elements=False, label_nodes=False)
        ax.set_title(f"{title}  ({len(mesh.nodes)} nodes, {len(mesh.elements)} elements)", fontsize=12)
        ax.set_xlim(-0.4, 25.4)
        ax.set_ylim(-0.4, 9.4)
    save_figure(fig, stem)


def draw_labeled_full(mesh: MixedMesh, name: str, stem: Path) -> None:
    fig, ax = plt.subplots(figsize=(20.0, 8.4), constrained_layout=True)
    draw_mesh(ax, mesh, label_elements=True, label_nodes=True)
    ax.set_title(f"Fig. 16 tool-jig N=2 {name}: full labeled node/element connectivity", fontsize=13)
    ax.set_xlim(-0.55, 25.55)
    ax.set_ylim(-0.55, 9.55)
    save_figure(fig, stem)


def draw_labeled_zoom(
    mesh: MixedMesh,
    name: str,
    stem: Path,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    title_suffix: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8.7, 9.0), constrained_layout=True)
    draw_mesh(ax, mesh, label_elements=True, label_nodes=True)
    ax.set_title(f"Fig. 16 tool-jig N=2 {name}: {title_suffix} labeled connectivity", fontsize=12)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    save_figure(fig, stem)


def draw_mesh(ax, mesh: MixedMesh, *, label_elements: bool, label_nodes: bool) -> None:
    for element_id, element in enumerate(mesh.elements, start=1):
        polygon = element_polygon(mesh, element)
        face, edge, linewidth = style_for_kind(element.kind)
        ax.add_patch(
            Polygon(
                polygon,
                closed=True,
                facecolor=face,
                edgecolor=edge,
                linewidth=linewidth,
                zorder=1,
            )
        )
        if label_elements:
            centroid = polygon_centroid(polygon)
            ax.text(
                centroid[0],
                centroid[1],
                f"e{element_id}",
                ha="center",
                va="center",
                fontsize=4.5,
                color="#9f1239",
                clip_on=True,
                zorder=4,
            )

    if label_nodes:
        xy = mesh.nodes
        ax.scatter(xy[:, 0], xy[:, 1], s=8, color="#1d4ed8", zorder=5)
        for node_id, (x, y) in enumerate(xy, start=1):
            ax.text(
                float(x),
                float(y),
                str(node_id),
                ha="center",
                va="center",
                fontsize=4.2,
                color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.72),
                clip_on=True,
                zorder=6,
            )
    else:
        xy = mesh.nodes
        ax.scatter(xy[:, 0], xy[:, 1], s=5, color="#1d4ed8", zorder=5)

    draw_exact_slot(ax)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_exact_slot(ax) -> None:
    left_center = np.array([5.0, 4.5])
    right_center = np.array([20.0, 4.5])
    radius = 2.0
    theta_l = np.linspace(0.5 * np.pi, 1.5 * np.pi, 240)
    theta_r = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 240)
    style = dict(color="#111827", lw=0.55, ls=(0, (3.0, 2.0)), zorder=7)
    ax.plot(left_center[0] + radius * np.cos(theta_l), left_center[1] + radius * np.sin(theta_l), **style)
    ax.plot(right_center[0] + radius * np.cos(theta_r), right_center[1] + radius * np.sin(theta_r), **style)
    ax.plot([5.0, 20.0], [2.5, 2.5], **style)
    ax.plot([5.0, 20.0], [6.5, 6.5], **style)


def style_for_kind(kind: str) -> tuple[str, str, float]:
    if kind == "T5":
        return "#dbeafe", "#1d4ed8", 0.82
    return "#ffffff", "#525252", 0.45


def polygon_centroid(polygon: np.ndarray) -> np.ndarray:
    return np.mean(np.asarray(polygon, dtype=float), axis=0)


def save_figure(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=320, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
