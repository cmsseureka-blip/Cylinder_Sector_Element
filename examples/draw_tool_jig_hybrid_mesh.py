from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tool_jig_hybrid"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = geometry_metrics()
    write_csv(rows, OUT / "tool_jig_hybrid_geometry_metrics.csv")
    write_latex(rows, OUT / "tool_jig_hybrid_geometry_metrics_table.tex")
    draw_mesh_comparison()
    print("Tool-jig hybrid mesh geometry metrics")
    for row in rows:
        print(row)


def geometry_metrics() -> list[dict[str, float | int | str]]:
    radius = 0.60
    q4_segments = 8
    hybrid_segments = 8
    q4_area = 0.5 * q4_segments * radius**2 * np.sin(2.0 * np.pi / q4_segments)
    exact_area = np.pi * radius**2
    chord_sagitta = radius * (1.0 - np.cos(np.pi / q4_segments))
    return [
        {
            "mesh": "all_Q4_chordal",
            "curved_elements": 0,
            "q4_like_elements": 80,
            "hole_boundary_error": chord_sagitta,
            "hole_area_error": abs(q4_area - exact_area) / exact_area,
        },
        {
            "mesh": "hybrid_local_trig",
            "curved_elements": hybrid_segments,
            "q4_like_elements": 64,
            "hole_boundary_error": 0.0,
            "hole_area_error": 0.0,
        },
    ]


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l r r r r}",
        r"\hline",
        r"Mesh & Curved elems. & Q4-like elems. & Hole boundary err. & Hole area err. \\",
        r"\hline",
    ]
    for row in rows:
        mesh_name = str(row["mesh"]).replace("_", r"\_")
        lines.append(
            f"{mesh_name} & "
            f"{int(row['curved_elements'])} & "
            f"{int(row['q4_like_elements'])} & "
            f"{float(row['hole_boundary_error']):.3e} & "
            f"{float(row['hole_area_error']):.3e} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def draw_mesh_comparison() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    draw_tool_jig_mesh(axes[0], hybrid=False)
    draw_tool_jig_mesh(axes[1], hybrid=True)
    axes[0].set_title("all-Q4 chordal mesh", fontsize=11)
    axes[1].set_title("hybrid mesh: local trig sector + Q4", fontsize=11)
    fig.savefig(OUT / "tool_jig_hybrid_mesh.pdf", bbox_inches="tight")
    fig.savefig(OUT / "tool_jig_hybrid_mesh.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_tool_jig_mesh(ax, hybrid: bool) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.25, 7.35)
    ax.set_ylim(-0.25, 3.95)
    q4_face = "#ffffff"
    q4_edge = "#5f6368"
    trig_face = "#d9ecff"
    trig_edge = "#2b6cb0"
    # Simplified tool-jig outline: rectangular shank with a circular bolt-hole region.
    outline = np.array([[0.0, 0.0], [7.0, 0.0], [7.0, 3.6], [0.0, 3.6]])
    ax.add_patch(Polygon(outline, closed=True, facecolor="#ffffff", edgecolor="#222222", linewidth=1.1, zorder=-3))

    center = np.array([1.75, 1.80])
    hole_radius = 0.60
    collar_radius = 1.12
    box_radius = 1.75

    draw_background_q4_grid(ax, q4_edge)
    draw_outer_q4_blocks(ax, center, box_radius, collar_radius, q4_face, q4_edge)

    if hybrid:
        draw_trig_collar(ax, center, hole_radius, collar_radius, trig_face, trig_edge)
        draw_hole(ax, center, hole_radius, exact=True)
        ax.text(1.75, 0.18, "local trig sector patch", ha="center", fontsize=8, color=trig_edge)
    else:
        draw_q4_chordal_hole_ring(ax, center, hole_radius, collar_radius, q4_face, q4_edge)
        draw_hole(ax, center, hole_radius, exact=False)
        ax.text(1.75, 0.18, "chordal hole boundary", ha="center", fontsize=8, color=q4_edge)

    # Far field Q4 shank.
    for x in np.linspace(3.5, 7.0, 5):
        ax.plot([x, x], [0.0, 3.6], color=q4_edge, linewidth=0.55)
    for y in np.linspace(0.0, 3.6, 5):
        ax.plot([3.5, 7.0], [y, y], color=q4_edge, linewidth=0.55)

    # Local labels/legend.
    ax.add_patch(Polygon(np.array([[5.25, 3.15], [5.55, 3.15], [5.55, 3.35], [5.25, 3.35]]), facecolor=q4_face, edgecolor=q4_edge, linewidth=0.6))
    ax.text(5.62, 3.25, "Q4", va="center", fontsize=8)
    if hybrid:
        ax.add_patch(Polygon(np.array([[6.15, 3.15], [6.45, 3.15], [6.45, 3.35], [6.15, 3.35]]), facecolor=trig_face, edgecolor=trig_edge, linewidth=0.8))
        ax.text(6.52, 3.25, "trig", va="center", fontsize=8)


def draw_background_q4_grid(ax, edge_color: str) -> None:
    for x in [0.0, 3.5, 7.0]:
        ax.plot([x, x], [0.0, 3.6], color=edge_color, linewidth=0.55, alpha=0.65)
    for y in [0.0, 0.9, 1.8, 2.7, 3.6]:
        ax.plot([0.0, 7.0], [y, y], color=edge_color, linewidth=0.45, alpha=0.35)


def draw_outer_q4_blocks(
    ax,
    center: np.ndarray,
    box_radius: float,
    collar_radius: float,
    face_color: str,
    edge_color: str,
) -> None:
    square = square_points(center, box_radius)
    ring = square_points(center, collar_radius)
    for i in range(4):
        p0 = square[i]
        p1 = square[(i + 1) % 4]
        q1 = ring[(i + 1) % 4]
        q0 = ring[i]
        ax.add_patch(Polygon(np.vstack([p0, p1, q1, q0]), closed=True, facecolor=face_color, edgecolor=edge_color, linewidth=0.7))
    for p in square:
        ax.scatter([p[0]], [p[1]], s=10, color=edge_color, zorder=3)


def draw_q4_chordal_hole_ring(
    ax,
    center: np.ndarray,
    radius: float,
    collar_radius: float,
    face_color: str,
    edge_color: str,
) -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
    inner = np.array([center + radius * np.array([np.cos(a), np.sin(a)]) for a in angles])
    outer = np.array([center + collar_radius * np.array([np.cos(a), np.sin(a)]) for a in angles])
    for i in range(8):
        poly = np.vstack([inner[i], inner[(i + 1) % 8], outer[(i + 1) % 8], outer[i]])
        ax.add_patch(Polygon(poly, closed=True, facecolor=face_color, edgecolor=edge_color, linewidth=0.8))
    ax.scatter(inner[:, 0], inner[:, 1], s=12, color=edge_color, zorder=3)
    ax.scatter(outer[:, 0], outer[:, 1], s=12, color=edge_color, zorder=3)


def draw_trig_collar(
    ax,
    center: np.ndarray,
    radius: float,
    collar_radius: float,
    face_color: str,
    edge_color: str,
) -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, 9)
    for a0, a1 in zip(angles[:-1], angles[1:]):
        a = np.linspace(a0, a1, 30)
        inner = np.column_stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)])
        outer = np.column_stack([center[0] + collar_radius * np.cos(a), center[1] + collar_radius * np.sin(a)])
        poly = np.vstack([inner, outer[::-1]])
        ax.add_patch(Polygon(poly, closed=True, facecolor=face_color, edgecolor=edge_color, linewidth=0.8))
        amid = 0.5 * (a0 + a1)
        for aa in (a0, amid, a1):
            p0 = center + radius * np.array([np.cos(aa), np.sin(aa)])
            p1 = center + collar_radius * np.array([np.cos(aa), np.sin(aa)])
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=edge_color, linewidth=0.55)
    node_angles = np.linspace(0.0, 2.0 * np.pi, 17)[:-1]
    for rr in (radius, collar_radius):
        pts = np.array([center + rr * np.array([np.cos(a), np.sin(a)]) for a in node_angles])
        ax.scatter(pts[:, 0], pts[:, 1], s=10, color=edge_color, zorder=3)


def draw_hole(ax, center: np.ndarray, radius: float, exact: bool) -> None:
    if exact:
        a = np.linspace(0.0, 2.0 * np.pi, 160)
    else:
        a = np.linspace(0.0, 2.0 * np.pi, 9)
    pts = np.column_stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)])
    ax.fill(pts[:, 0], pts[:, 1], color="white", zorder=5)
    ax.plot(pts[:, 0], pts[:, 1], color="#222222", linewidth=1.0, zorder=6)


def square_points(center: np.ndarray, radius: float) -> np.ndarray:
    return np.array(
        [
            center + [-radius, -radius],
            center + [radius, -radius],
            center + [radius, radius],
            center + [-radius, radius],
        ],
        dtype=float,
    )


if __name__ == "__main__":
    main()
