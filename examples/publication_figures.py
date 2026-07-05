from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon, Rectangle, Wedge
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from figure_style import (  # noqa: E402
    ELEMENT_ORDER,
    ELEMENT_STYLES,
    apply_journal_style,
    clean_axes,
    format_log_axes,
    save_figure,
)
from plate_element import (  # noqa: E402
    AnnularSectorSolidGeometry,
    AnnularSectorTrigSolidGeometry,
    annular_sector_solid_B_matrix,
    annular_sector_solid_mesh,
    annular_sector_trig_solid_B_matrix,
    annular_sector_trig_solid_mesh,
    annular_sector_trig_shape_functions,
)
from plate_element.sector import trig_angular_shape_functions  # noqa: E402


OUT = ROOT / "output"
TRIG_OUT = OUT / "trig_sector_candidate"
ADD_OUT = OUT / "cylindrical_sector_additional_benchmarks"
ELLIPTIC_OUT = OUT / "elliptic_sector_extension"
TRANSITION_OUT = OUT / "transition_element"


def main() -> None:
    apply_journal_style()
    TRIG_OUT.mkdir(parents=True, exist_ok=True)
    ADD_OUT.mkdir(parents=True, exist_ok=True)
    ELLIPTIC_OUT.mkdir(parents=True, exist_ok=True)
    TRANSITION_OUT.mkdir(parents=True, exist_ok=True)

    save_intro_coordinate_definition()
    save_reference_natural_displacement_mapping()
    save_half_full_annulus_modeling_comparison()
    save_trig_natural_mapping()
    save_trig_angular_basis()
    save_coordinate_reproduction_comparison()
    save_trig_basis_coordinate_reproduction()
    save_rigid_rotation_coordinate_requirement()
    save_coordinate_to_affine_flow()
    save_trig_shape_function_surfaces()
    save_representative_shape_function()
    save_trig_solid_element_3d()
    save_affine_completeness_demo()
    save_quadrature_points_figure()
    save_lame_benchmark_setup()
    save_lame_error_panels()
    save_trig_radial_refinement()
    save_finite_length_setup()
    save_finite_length_error_plot()
    save_finite_length_ur_plot()
    save_pressure_patch_geometry()
    save_pressure_distribution()
    save_pressure_patch_error_plot()
    save_elliptic_sector_figure()
    save_transition_element_figure()
    save_center_cell_figure()


def save_intro_coordinate_definition() -> None:
    ri, ro = 0.55, 1.0
    ts, te = np.deg2rad(18.0), np.deg2rad(78.0)
    phi = te - ts
    r0, s0 = 0.62, 0.64
    theta0 = ts + phi * s0
    radius0 = ri + (ro - ri) * r0
    theta = np.linspace(ts, te, 220)

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.15), constrained_layout=True)

    ax = axes[0]
    draw_annular_sector(ax, ri, ro, ts, te, facecolor="#f4f8fb", edgecolor="#1f4e79", linewidth=1.2)
    ax.plot(ri * np.cos(theta), ri * np.sin(theta), color="#1f4e79", linewidth=1.2)
    ax.plot(ro * np.cos(theta), ro * np.sin(theta), color="#1f4e79", linewidth=1.2)
    for th, text, offset in ((ts, r"$s=0$", (0.07, -0.04)), (te, r"$s=1$", (0.02, 0.07))):
        ax.plot([ri * np.cos(th), ro * np.cos(th)], [ri * np.sin(th), ro * np.sin(th)], color="#1f4e79", linewidth=1.1)
        ax.text(1.08 * np.cos(th) + offset[0], 1.08 * np.sin(th) + offset[1], text, fontsize=9, color="#1f4e79")

    ax.scatter([0.0], [0.0], s=14, color="0.20", zorder=5)
    ax.plot([0.0, radius0 * np.cos(theta0)], [0.0, radius0 * np.sin(theta0)], color="0.35", linewidth=0.9, linestyle=(0, (4, 3)))
    ax.scatter([radius0 * np.cos(theta0)], [radius0 * np.sin(theta0)], s=36, color="#d62728", edgecolor="white", linewidth=0.55, zorder=5)
    ax.text(radius0 * np.cos(theta0) + 0.04, radius0 * np.sin(theta0) + 0.03, r"$(R,\theta)$", fontsize=9, color="#9f1f1f")

    ax.annotate(
        "",
        xy=(ri * np.cos(ts - 0.055), ri * np.sin(ts - 0.055)),
        xytext=(0.02 * np.cos(ts - 0.055), 0.02 * np.sin(ts - 0.055)),
        arrowprops=dict(arrowstyle="<->", linewidth=0.85, color="0.25"),
    )
    ax.text(0.46 * np.cos(ts - 0.22) + 0.05, 0.46 * np.sin(ts - 0.22) - 0.08, r"$R_i$", fontsize=9, color="0.25")

    ax.annotate(
        "",
        xy=(ro * np.cos(te + 0.05), ro * np.sin(te + 0.05)),
        xytext=(0.02 * np.cos(te + 0.05), 0.02 * np.sin(te + 0.05)),
        arrowprops=dict(arrowstyle="<->", linewidth=0.85, color="0.25"),
    )
    ax.text(0.61 * np.cos(te + 0.09) - 0.08, 0.61 * np.sin(te + 0.09), r"$R_o$", fontsize=9, color="0.25")

    tm = 0.5 * (ts + te)
    ax.annotate(
        "",
        xy=(ro * np.cos(tm), ro * np.sin(tm)),
        xytext=(ri * np.cos(tm), ri * np.sin(tm)),
        arrowprops=dict(arrowstyle="<->", linewidth=1.0, color="#d62728"),
    )
    ax.text(0.79 * np.cos(tm) - 0.06, 0.79 * np.sin(tm) + 0.05, r"$\Delta R$", fontsize=10, color="#b51d1d")

    ax.add_patch(Arc((0, 0), 0.34, 0.34, theta1=0, theta2=np.degrees(ts), color="0.35", linewidth=0.9))
    ax.text(0.20 * np.cos(0.55 * ts), 0.20 * np.sin(0.55 * ts) + 0.02, r"$\theta_s$", fontsize=9, color="0.30")
    ax.add_patch(Arc((0, 0), 0.50, 0.50, theta1=np.degrees(ts), theta2=np.degrees(te), color="#1f77b4", linewidth=1.1))
    ax.text(0.34 * np.cos(tm), 0.34 * np.sin(tm) + 0.03, r"$\phi$", fontsize=11, color="#1f77b4")
    ax.text(0.73 * np.cos(ts) + 0.02, 0.73 * np.sin(ts) - 0.07, r"$\theta=\theta_s$", fontsize=8.4, color="0.35")
    ax.text(0.73 * np.cos(te) - 0.12, 0.73 * np.sin(te) + 0.04, r"$\theta=\theta_s+\phi$", fontsize=8.4, color="0.35")
    ax.text(ri * np.cos(tm) - 0.19, ri * np.sin(tm), r"$r=0$", fontsize=8.5, color="#1f4e79")
    ax.text(ro * np.cos(tm) + 0.02, ro * np.sin(tm), r"$r=1$", fontsize=8.5, color="#1f4e79")
    ax.set_title("(a) Physical annular sector")
    ax.set_aspect("equal")
    ax.set_xlim(-0.10, 1.18)
    ax.set_ylim(-0.08, 1.22)
    ax.axis("off")

    ax = axes[1]
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="#fbfbfb", edgecolor="0.18", linewidth=1.25))
    ax.plot([r0, r0], [0.0, s0], color="0.62", linestyle=(0, (4, 3)), linewidth=0.85)
    ax.plot([0.0, r0], [s0, s0], color="0.62", linestyle=(0, (4, 3)), linewidth=0.85)
    ax.scatter([r0], [s0], s=36, color="#d62728", edgecolor="white", linewidth=0.55, zorder=5)
    ax.text(r0 + 0.045, s0 + 0.025, r"$(r,s)$", fontsize=9, color="#9f1f1f")
    ax.annotate("", xy=(0.84, 0.14), xytext=(0.35, 0.14), arrowprops=dict(arrowstyle="->", linewidth=1.0, color="#cc79a7"))
    ax.annotate("", xy=(0.35, 0.72), xytext=(0.35, 0.14), arrowprops=dict(arrowstyle="->", linewidth=1.0, color="#cc79a7"))
    ax.text(0.86, 0.10, r"$r$", fontsize=11, color="#8e4f75")
    ax.text(0.31, 0.75, r"$s$", fontsize=11, color="#8e4f75")
    ax.text(-0.03, -0.08, r"$(0,0)$", fontsize=8.5, ha="right", va="top")
    ax.text(1.02, -0.08, r"$(1,0)$", fontsize=8.5, ha="left", va="top")
    ax.text(-0.03, 1.03, r"$(0,1)$", fontsize=8.5, ha="right", va="bottom")
    ax.text(1.02, 1.03, r"$(1,1)$", fontsize=8.5, ha="left", va="bottom")
    ax.text(0.52, -0.15, r"$R=R_i+\Delta R\,r$", ha="center", fontsize=9.2)
    ax.text(0.52, -0.27, r"$\theta=\theta_s+\phi s$", ha="center", fontsize=9.2)
    ax.set_title("(b) Unit natural domain")
    ax.set_aspect("equal")
    ax.set_xlim(-0.20, 1.20)
    ax.set_ylim(-0.32, 1.18)
    ax.axis("off")

    fig.add_artist(
        FancyArrowPatch(
            (0.462, 0.57),
            (0.540, 0.57),
            transform=fig.transFigure,
            arrowstyle="->",
            connectionstyle="arc3,rad=-0.18",
            mutation_scale=13,
            linewidth=1.0,
            color="#1f77b4",
        )
    )
    fig.text(0.501, 0.62, "natural-coordinate mapping", fontsize=8.8, ha="center", color="#1f77b4")
    save_figure(fig, TRIG_OUT / "intro_coordinate_definition")


def save_half_full_annulus_modeling_comparison() -> None:
    ri, ro = 0.55, 1.0
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.2), constrained_layout=True)

    def xy(radius: float, theta: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        return radius * np.cos(theta), radius * np.sin(theta)

    def setup_axis(ax, title: str) -> None:
        ax.set_title(title, pad=4)
        ax.set_aspect("equal")
        ax.axis("off")

    def draw_exact_reference(ax, ts: float, te: float) -> None:
        theta = np.linspace(ts, te, 300)
        for radius in (ri, ro):
            x, y = xy(radius, theta)
            ax.plot(x, y, color="#1f77b4", linewidth=0.85, linestyle=(0, (4, 3)), alpha=0.55)

    def draw_trig_sector_block(ax, sectors: list[tuple[float, float]], note: str) -> None:
        colors = ["#dceaf7", "#e9f2fb"]
        for index, (ts, te) in enumerate(sectors):
            draw_annular_sector(
                ax,
                ri,
                ro,
                ts,
                te,
                facecolor=colors[index % len(colors)],
                edgecolor="#1f4e79",
                linewidth=1.15,
                alpha=0.98,
                zorder=1,
            )
            for th in (ts, 0.5 * (ts + te), te):
                ax.plot(
                    [ri * np.cos(th), ro * np.cos(th)],
                    [ri * np.sin(th), ro * np.sin(th)],
                    color="#1f4e79",
                    linewidth=0.9,
                    zorder=3,
                )
        node_angles = sorted(
            {
                round(float(np.mod(value, 2.0 * np.pi)), 12)
                for sector in sectors
                for value in (sector[0], 0.5 * (sector[0] + sector[1]), sector[1])
            }
        )
        for th in node_angles:
            for radius in (ri, ro):
                ax.scatter(*xy(radius, th), s=22, color="#1f77b4", edgecolor="white", linewidth=0.45, zorder=4)
        ax.text(0.0, -1.23, note, ha="center", va="top", fontsize=8.5, color="#1f4e79")

    def draw_linear_mesh(ax, ts: float, te: float, divisions: int, note: str) -> None:
        draw_exact_reference(ax, ts, te)
        values = np.linspace(ts, te, divisions + 1)
        for th0, th1 in zip(values[:-1], values[1:]):
            polygon = np.array(
                [
                    xy(ri, th0),
                    xy(ro, th0),
                    xy(ro, th1),
                    xy(ri, th1),
                ],
                dtype=float,
            )
            ax.add_patch(
                Polygon(
                    polygon,
                    closed=True,
                    facecolor="#f4f4f4",
                    edgecolor="0.35",
                    linewidth=0.55,
                    zorder=2,
                )
            )
        for th in values:
            ax.plot(
                [ri * np.cos(th), ro * np.cos(th)],
                [ri * np.sin(th), ro * np.sin(th)],
                color="0.45",
                linewidth=0.45,
                zorder=3,
            )
        scatter_angles = sorted({round(float(np.mod(th, 2.0 * np.pi)), 12) for th in values})
        for th in scatter_angles:
            for radius in (ri, ro):
                ax.scatter(*xy(radius, th), s=11, color="0.25", edgecolor="white", linewidth=0.25, zorder=4)
        delta = ro * (1.0 - np.cos(0.5 * (te - ts) / divisions))
        ax.text(
            0.0,
            -1.23,
            note + "\n" + rf"$\delta_\Gamma/R_o={delta / ro:.2e}$",
            ha="center",
            va="top",
            fontsize=8.5,
            color="0.25",
        )

    draw_trig_sector_block(axes[0, 0], [(0.0, np.pi)], r"one sector, 6 unique nodes")
    draw_linear_mesh(axes[0, 1], 0.0, np.pi, 2, r"two Q4 sectors, 6 unique nodes")
    draw_trig_sector_block(axes[1, 0], [(0.0, np.pi), (np.pi, 2.0 * np.pi)], r"two sectors, 8 unique nodes")
    draw_linear_mesh(axes[1, 1], 0.0, 2.0 * np.pi, 4, r"four Q4 sectors, 8 unique nodes")

    setup_axis(axes[0, 0], r"(a) Proposed, $180^\circ$")
    setup_axis(axes[0, 1], r"(b) Conventional, $180^\circ$")
    setup_axis(axes[1, 0], r"(c) Proposed, $360^\circ$")
    setup_axis(axes[1, 1], r"(d) Conventional, $360^\circ$")

    for ax in axes.flat:
        ax.set_xlim(-1.22, 1.22)
        ax.set_ylim(-1.34, 1.22)

    save_figure(fig, TRIG_OUT / "half_full_annulus_modeling_comparison")


def save_reference_natural_displacement_mapping() -> None:
    ri, ro = 0.56, 1.0
    ts, te = np.deg2rad(16.0), np.deg2rad(74.0)
    tm = 0.5 * (ts + te)
    theta = np.linspace(ts, te, 180)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.15), constrained_layout=True)

    def sector_xy(radius: float, angle: float) -> tuple[float, float]:
        return radius * np.cos(angle), radius * np.sin(angle)

    node_angles = (ts, tm, te)
    natural_nodes = [(0.0, 0.0), (1.0, 0.0), (0.0, 0.5), (1.0, 0.5), (0.0, 1.0), (1.0, 1.0)]
    physical_nodes = np.asarray([sector_xy(radius, angle) for angle in node_angles for radius in (ri, ro)])

    ax = axes[0]
    bg_angles = np.linspace(ts - 0.42, te + 0.42, 7)
    bg_theta = np.linspace(ts - 0.42, te + 0.42, 220)
    for radius in np.linspace(ri - 0.16, ro + 0.16, 5):
        ax.plot(radius * np.cos(bg_theta), radius * np.sin(bg_theta), color="0.55", linewidth=0.7, linestyle=(0, (4, 3)))
    for angle in bg_angles:
        ax.plot(
            [(ri - 0.16) * np.cos(angle), (ro + 0.16) * np.cos(angle)],
            [(ri - 0.16) * np.sin(angle), (ro + 0.16) * np.sin(angle)],
            color="0.55",
            linewidth=0.7,
            linestyle=(0, (4, 3)),
        )

    draw_annular_sector(ax, ri, ro, ts, te, facecolor="#f7f8fa", edgecolor="0.15", linewidth=1.25, zorder=2)
    for radius in (ri, ro):
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="0.15", linewidth=1.1, zorder=3)
    for angle in node_angles:
        ax.plot([ri * np.cos(angle), ro * np.cos(angle)], [ri * np.sin(angle), ro * np.sin(angle)], color="0.20", linewidth=1.05, zorder=3)
    ax.scatter(physical_nodes[:, 0], physical_nodes[:, 1], s=34, color="0.05", edgecolor="white", linewidth=0.55, zorder=4)
    label_offsets = [(-0.060, -0.020), (0.035, -0.025), (-0.070, 0.000), (0.040, 0.010), (-0.055, 0.030), (0.030, 0.040)]
    for i, (point, offset) in enumerate(zip(physical_nodes, label_offsets), 1):
        ax.text(point[0] + offset[0], point[1] + offset[1], str(i), fontsize=8.5, ha="center", va="center")
    ax.annotate("", xy=(0.22, -0.19), xytext=(-0.10, -0.19), arrowprops=dict(arrowstyle="->", linewidth=0.9, color="0.25"))
    ax.annotate("", xy=(-0.10, 0.13), xytext=(-0.10, -0.19), arrowprops=dict(arrowstyle="->", linewidth=0.9, color="0.25"))
    ax.text(0.23, -0.24, r"$\mathbf{i}_x,\ x$", fontsize=8.5)
    ax.text(-0.18, 0.14, r"$\mathbf{i}_y,\ y$", fontsize=8.5, rotation=90)
    ax.text(0.98 * np.cos(tm), 0.98 * np.sin(tm) - 0.09, r"$\Omega_0^m$", fontsize=9, color="0.20", ha="center")
    ax.set_aspect("equal")
    ax.set_xlim(-0.25, 1.18)
    ax.set_ylim(-0.30, 1.16)
    ax.axis("off")

    ax = axes[1]
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="0.15", linewidth=1.25))
    ax.plot([0.0, 1.0], [0.5, 0.5], color="0.60", linewidth=0.8, linestyle=(0, (4, 3)))
    ax.scatter([p[0] for p in natural_nodes], [p[1] for p in natural_nodes], color="0.05", edgecolor="white", linewidth=0.55, s=34, zorder=4)
    natural_labels = [
        r"1$(0,0)$",
        r"2$(1,0)$",
        r"3$(0,\frac{1}{2})$",
        r"4$(1,\frac{1}{2})$",
        r"5$(0,1)$",
        r"6$(1,1)$",
    ]
    label_pos = [(-0.10, -0.07), (1.12, -0.07), (-0.16, 0.50), (1.16, 0.50), (-0.10, 1.07), (1.12, 1.07)]
    for text, xy in zip(natural_labels, label_pos):
        ax.text(xy[0], xy[1], text, fontsize=7.8, ha="center", va="center")
    ax.annotate("", xy=(0.74, 0.19), xytext=(0.43, 0.19), arrowprops=dict(arrowstyle="->", linewidth=1.0, color="#cc79a7"))
    ax.annotate("", xy=(0.43, 0.55), xytext=(0.43, 0.19), arrowprops=dict(arrowstyle="->", linewidth=1.0, color="#cc79a7"))
    ax.text(0.76, 0.16, r"$r$", color="#8e4f75", fontsize=10)
    ax.text(0.40, 0.57, r"$s$", color="#8e4f75", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-0.23, 1.23)
    ax.set_ylim(-0.24, 1.18)
    ax.axis("off")

    fig.add_artist(
        FancyArrowPatch(
            (0.458, 0.57),
            (0.545, 0.57),
            transform=fig.transFigure,
            arrowstyle="->",
            connectionstyle="arc3,rad=-0.20",
            mutation_scale=13,
            linewidth=1.0,
            color="#1f77b4",
        )
    )
    fig.text(0.502, 0.62, "Mapping", fontsize=9.0, ha="center", color="#1f77b4")
    fig.text(0.288, 0.06, "(a)", fontsize=9.0, fontweight="bold", ha="center")
    fig.text(0.742, 0.06, "(b)", fontsize=9.0, fontweight="bold", ha="center")
    save_figure(fig, TRIG_OUT / "reference_natural_displacement_mapping")


def save_trig_natural_mapping() -> None:
    ri, ro = 0.55, 1.0
    ts, te = 0.0, 0.5 * np.pi
    tm = 0.5 * (ts + te)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.15), constrained_layout=True)

    def sector_nodes(angles: tuple[float, ...]) -> np.ndarray:
        nodes = []
        for theta in angles:
            for radius in (ri, ro):
                nodes.append((radius * np.cos(theta), radius * np.sin(theta)))
        return np.asarray(nodes, dtype=float)

    def draw_sector_layout(ax, angles: tuple[float, ...], node_color: str, title: str, subtitle: str) -> None:
        draw_annular_sector(ax, ri, ro, ts, te, facecolor="#f3f6f9", edgecolor="0.22", linewidth=1.2)
        theta = np.linspace(ts, te, 140)
        for radius in (ri, ro):
            ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="0.18", linewidth=1.0)
        for th in angles:
            ax.plot([ri * np.cos(th), ro * np.cos(th)], [ri * np.sin(th), ro * np.sin(th)], color="0.48", linewidth=0.9)
        if tm not in angles:
            ax.plot([ri * np.cos(tm), ro * np.cos(tm)], [ri * np.sin(tm), ro * np.sin(tm)], color="0.70", linewidth=0.8, linestyle="--")
        pts = sector_nodes(angles)
        ax.scatter(pts[:, 0], pts[:, 1], s=42, color=node_color, edgecolor="white", linewidth=0.6, zorder=4)
        ax.text(0.53, 0.12, subtitle, ha="center", va="center", fontsize=9, color=node_color, fontweight="bold")
        for th, text in zip((ts, tm, te), (r"$s=0$", r"$s=1/2$", r"$s=1$")):
            if th in angles or th == tm:
                xy = (1.07 * np.cos(th), 1.07 * np.sin(th))
                ax.text(xy[0], xy[1], text, fontsize=8, ha="center", va="center", color="0.25")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(-0.16, 1.14)
        ax.set_ylim(-0.16, 1.14)
        ax.axis("off")

    draw_sector_layout(
        axes[0],
        (ts, te),
        "#6b6b6b",
        "(a) Conventional sector",
        "2 angular nodes",
    )
    axes[0].text(0.56, 0.30, r"linear in $s$", ha="center", fontsize=9, color="0.35")

    draw_sector_layout(
        axes[1],
        (ts, tm, te),
        "#1f77b4",
        "(b) Proposed sector",
        "3 angular nodes",
    )
    axes[1].text(0.48, 0.31, "mid-angle node", ha="center", fontsize=9, color="#1f77b4")

    ax = axes[2]
    ax.arrow(0.0, 0.0, 1.05, 0.0, width=0.004, head_width=0.035, head_length=0.040, color="0.25", length_includes_head=True)
    ax.arrow(0.0, 0.0, 0.0, 1.05, width=0.004, head_width=0.035, head_length=0.040, color="0.25", length_includes_head=True)
    theta = np.linspace(ts, te, 140)
    ax.plot(np.cos(theta), np.sin(theta), color="#1f77b4", linewidth=2.0)
    th = 0.58 * te
    x, y = np.cos(th), np.sin(th)
    ax.plot([x, x], [0.0, y], color="0.55", linestyle="--", linewidth=0.9)
    ax.plot([0.0, x], [y, y], color="0.55", linestyle="--", linewidth=0.9)
    ax.scatter([x], [y], color="#1f77b4", edgecolor="white", linewidth=0.6, s=46, zorder=4)
    ax.add_patch(Arc((0, 0), 0.55, 0.55, theta1=0, theta2=np.degrees(th), color="0.35", linewidth=1.0))
    ax.text(0.33, 0.09, r"$\theta$", fontsize=10)
    ax.text(0.50, -0.12, r"$x=R\cos\theta$", ha="center", fontsize=10)
    ax.text(-0.16, 0.52, r"$y=R\sin\theta$", va="center", rotation=90, fontsize=10)
    ax.text(
        0.20,
        0.91,
        r"reproduce $1,\cos\theta,\sin\theta$",
        ha="left",
        fontsize=9.5,
        color="#1f77b4",
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
    )
    ax.text(
        0.20,
        0.74,
        "so the circular coordinates\nare represented exactly",
        ha="left",
        fontsize=8.8,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
    )
    ax.set_title("(c) Geometry interpretation")
    ax.set_aspect("equal")
    ax.set_xlim(-0.18, 1.16)
    ax.set_ylim(-0.18, 1.16)
    ax.axis("off")
    save_figure(fig, TRIG_OUT / "trig_natural_mapping")


def save_trig_angular_basis() -> None:
    angle = 0.5 * np.pi
    s = np.linspace(0.0, 1.0, 500)
    psi = trig_angular_shape_functions(s, angle)
    theta = angle * s
    theta_nodes = np.array([0.0, 0.5 * angle, angle])
    cos_repro = psi @ np.cos(theta_nodes)
    sin_repro = psi @ np.sin(theta_nodes)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), constrained_layout=True)
    colors = ["#4c78a8", "#59a14f", "#e15759"]
    ax = axes[0]
    for i, color in enumerate(colors):
        ax.plot(s, psi[:, i], color=color, label=rf"$\Psi_{i + 1}$")
        ax.scatter([0.0, 0.5, 1.0], trig_angular_shape_functions(np.array([0.0, 0.5, 1.0]), angle)[:, i], color=color, s=28, zorder=3)
    ax.axhline(0.0, color="0.25", linewidth=0.7)
    ax.set_xlabel(r"$s$")
    ax.set_ylabel(r"$\Psi_b(s)$")
    ax.set_title("(a) Angular basis")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    clean_axes(ax, grid=True)

    ax = axes[1]
    ax.plot(s, np.cos(theta), color="#1f77b4", label=r"$\cos\theta$")
    ax.plot(s, cos_repro, color="#1f77b4", linestyle="--", linewidth=1.7, label=r"reproduced $\cos\theta$")
    ax.plot(s, np.sin(theta), color="#d62728", label=r"$\sin\theta$")
    ax.plot(s, sin_repro, color="#d62728", linestyle="--", linewidth=1.7, label=r"reproduced $\sin\theta$")
    ax.set_xlabel(r"$s$")
    ax.set_ylabel("coordinate function")
    ax.set_title("(b) Exact reproduction")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    clean_axes(ax, grid=True)
    save_figure(fig, TRIG_OUT / "trig_angular_basis")


def save_coordinate_reproduction_comparison() -> None:
    angle = 0.5 * np.pi
    s = np.linspace(0.0, 1.0, 500)
    theta = angle * s
    theta_nodes = np.array([0.0, 0.5 * angle, angle])

    exact_cos = np.cos(theta)
    exact_sin = np.sin(theta)
    trig_cos = trig_reproduction(s, angle, theta_nodes, "cos")
    trig_sin = trig_reproduction(s, angle, theta_nodes, "sin")
    poly_cos = poly_reproduction(s, theta_nodes, "cos")
    poly_sin = poly_reproduction(s, theta_nodes, "sin")

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.85), constrained_layout=True)
    colors = {
        "exact": "#111827",
        "trig": ELEMENT_STYLES.get("trig12", {"color": "#2f6db3"})["color"],
        "poly": "#c2410c",
    }

    panels = [
        (axes[0], exact_cos, trig_cos, poly_cos, r"$\cos\theta(s)$"),
        (axes[1], exact_sin, trig_sin, poly_sin, r"$\sin\theta(s)$"),
    ]
    for i, (ax, exact, trig, poly, title) in enumerate(panels):
        ax.plot(s, exact, color=colors["exact"], linewidth=2.0, label="exact")
        ax.plot(s, trig, color=colors["trig"], linewidth=1.8, linestyle="--", label="trigonometric")
        ax.plot(s, poly, color=colors["poly"], linewidth=1.8, linestyle=":", label="quadratic polynomial")
        ax.scatter([0.0, 0.5, 1.0], np.interp([0.0, 0.5, 1.0], s, exact), color=colors["exact"], s=18, zorder=4)
        ax.set_title(f"({chr(97 + i)}) {title}")
        ax.set_xlabel(r"$s$")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.05, 1.05)
        clean_axes(ax, grid=True)
    axes[0].set_ylabel("coordinate function")
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower center")

    ax = axes[2]
    trig_error = np.maximum(np.abs(exact_cos - trig_cos), np.abs(exact_sin - trig_sin))
    poly_cos_error = np.abs(exact_cos - poly_cos)
    poly_sin_error = np.abs(exact_sin - poly_sin)
    ax.semilogy(s, np.maximum(trig_error, 1.0e-16), color=colors["trig"], linewidth=1.8, linestyle="--", label="trigonometric")
    ax.semilogy(s, np.maximum(poly_cos_error, 1.0e-16), color=colors["poly"], linewidth=1.8, linestyle="-", label=r"quadratic, $\cos\theta$")
    ax.semilogy(s, np.maximum(poly_sin_error, 1.0e-16), color=colors["poly"], linewidth=1.8, linestyle=":", label=r"quadratic, $\sin\theta$")
    ax.set_title("(c) absolute error")
    ax.set_xlabel(r"$s$")
    ax.set_ylabel("error")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1.0e-16, 1.0e-1)
    ax.legend(frameon=False, fontsize=7.2, loc="upper center")
    clean_axes(ax, grid=True)
    save_figure(fig, TRIG_OUT / "angular_coordinate_reproduction_comparison")


def save_trig_basis_coordinate_reproduction() -> None:
    angle = 0.5 * np.pi
    s = np.linspace(0.0, 1.0, 500)
    psi = trig_angular_shape_functions(s, angle)
    theta = angle * s
    theta_nodes = np.array([0.0, 0.5 * angle, angle])

    exact_cos = np.cos(theta)
    exact_sin = np.sin(theta)
    trig_cos = trig_reproduction(s, angle, theta_nodes, "cos")
    trig_sin = trig_reproduction(s, angle, theta_nodes, "sin")
    poly_cos = poly_reproduction(s, theta_nodes, "cos")
    poly_sin = poly_reproduction(s, theta_nodes, "sin")

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4), constrained_layout=True)
    basis_colors = ["#111827", "#64748b", "#9ca3af"]
    compare_colors = {
        "exact": "#111827",
        "trig": ELEMENT_STYLES.get("trig12", {"color": "#2f6db3"})["color"],
        "poly": "#c2410c",
    }

    ax = axes[0, 0]
    for i, color in enumerate(basis_colors):
        ax.plot(s, psi[:, i], color=color, linewidth=1.8, label=rf"$\Psi_{i + 1}$")
        ax.scatter([0.0, 0.5, 1.0], trig_angular_shape_functions(np.array([0.0, 0.5, 1.0]), angle)[:, i], color=color, s=16, zorder=3)
    ax.axhline(0.0, color="0.30", linewidth=0.7)
    ax.set_title(r"(a) angular basis")
    ax.set_xlabel(r"$s$")
    ax.set_ylabel(r"$\Psi_b(s)$")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    clean_axes(ax, grid=True)

    for ax, exact, trig, poly, title in [
        (axes[0, 1], exact_cos, trig_cos, poly_cos, r"(b) $\cos\theta(s)$"),
        (axes[1, 0], exact_sin, trig_sin, poly_sin, r"(c) $\sin\theta(s)$"),
    ]:
        ax.plot(s, exact, color=compare_colors["exact"], linewidth=2.0, label="exact")
        ax.plot(s, trig, color=compare_colors["trig"], linewidth=1.8, linestyle="--", label="trigonometric")
        ax.plot(s, poly, color=compare_colors["poly"], linewidth=1.8, linestyle=":", label="quadratic polynomial")
        ax.scatter([0.0, 0.5, 1.0], np.interp([0.0, 0.5, 1.0], s, exact), color=compare_colors["exact"], s=16, zorder=4)
        ax.set_title(title)
        ax.set_xlabel(r"$s$")
        ax.set_ylabel("coordinate function")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.05, 1.05)
        clean_axes(ax, grid=True)
    axes[0, 1].legend(frameon=False, fontsize=7.2, loc="lower center")

    ax = axes[1, 1]
    trig_error = np.maximum(np.abs(exact_cos - trig_cos), np.abs(exact_sin - trig_sin))
    poly_cos_error = np.abs(exact_cos - poly_cos)
    poly_sin_error = np.abs(exact_sin - poly_sin)
    ax.semilogy(s, np.maximum(trig_error, 1.0e-16), color=compare_colors["trig"], linewidth=1.8, linestyle="--", label="trigonometric")
    ax.semilogy(s, np.maximum(poly_cos_error, 1.0e-16), color=compare_colors["poly"], linewidth=1.8, linestyle="-", label=r"quadratic, $\cos\theta$")
    ax.semilogy(s, np.maximum(poly_sin_error, 1.0e-16), color=compare_colors["poly"], linewidth=1.8, linestyle=":", label=r"quadratic, $\sin\theta$")
    ax.set_title("(d) absolute error")
    ax.set_xlabel(r"$s$")
    ax.set_ylabel("error")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1.0e-16, 1.0e-1)
    ax.legend(frameon=False, fontsize=7.0, loc="upper center")
    clean_axes(ax, grid=True)
    save_figure(fig, TRIG_OUT / "trig_basis_coordinate_reproduction")


def save_rigid_rotation_coordinate_requirement() -> None:
    ri, ro = 0.55, 1.0
    angle = 0.5 * np.pi
    theta = np.linspace(0.0, angle, 80)
    s = np.linspace(0.0, 1.0, 400)
    theta_s = angle * s
    linear_ux = linear_reproduction(s, np.array([0.0, angle]), "sin")
    linear_uy = linear_reproduction(s, np.array([0.0, angle]), "cos")

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), constrained_layout=True)

    ax = axes[0]
    draw_annular_sector(ax, ri, ro, 0.0, angle, facecolor="#f3f6f9", edgecolor="0.22", linewidth=1.1)
    for th in np.linspace(0.15, angle - 0.15, 6):
        radius = 0.78
        x = radius * np.cos(th)
        y = radius * np.sin(th)
        ux = -0.13 * np.sin(th)
        uy = 0.13 * np.cos(th)
        ax.arrow(x, y, ux, uy, width=0.006, head_width=0.035, head_length=0.035, color="#1f77b4", length_includes_head=True)
    ax.text(0.38, 0.34, r"$\mathbf{u}=\omega\,\mathbf{e}_z\times\mathbf{x}$", fontsize=10, ha="center")
    ax.text(0.56, 0.08, "rigid rotation", fontsize=11, color="#1f77b4", fontweight="bold", ha="center")
    ax.set_title("(a) Rotation field")
    ax.set_aspect("equal")
    ax.set_xlim(-0.10, 1.10)
    ax.set_ylim(-0.10, 1.10)
    ax.axis("off")

    ax = axes[1]
    ax.plot(s, -np.sin(theta_s), color="#1f77b4", linewidth=2.4, label=r"$u_x/(\omega R)=-\sin\theta$")
    ax.plot(s, np.cos(theta_s), color="#d62728", linewidth=2.4, label=r"$u_y/(\omega R)=\cos\theta$")
    ax.plot(s, -linear_ux, color="#1f77b4", linestyle="--", linewidth=1.5, alpha=0.65, label="linear endpoint fit")
    ax.plot(s, linear_uy, color="#d62728", linestyle="--", linewidth=1.5, alpha=0.65)
    ax.set_xlabel(r"$s$")
    ax.set_ylabel("normalized displacement")
    ax.set_title("(b) Required angular functions")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    clean_axes(ax, grid=True)

    ax = axes[2]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    steps = [
        (0.10, 0.78, 0.80, 0.13, "Rigid rotation"),
        (0.10, 0.56, 0.80, 0.13, r"needs $x,y$ reproduction"),
        (0.10, 0.34, 0.80, 0.13, r"needs $\cos\theta,\sin\theta$"),
        (0.10, 0.12, 0.80, 0.13, "trigonometric basis passes"),
    ]
    for i, (x, y, w, h, text) in enumerate(steps):
        face = "#e8f1fb" if i == 3 else "#f5f6f8"
        edge = "#1f77b4" if i == 3 else "0.35"
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, fontweight="bold" if i == 3 else None)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((0.50, y), (0.50, y - 0.09), arrowstyle="->", mutation_scale=12, linewidth=1.0, color="0.25"))
    ax.set_title("(c) Consistency requirement")
    save_figure(fig, TRIG_OUT / "rigid_rotation_coordinate_requirement")


def save_coordinate_to_affine_flow() -> None:
    fig, ax = plt.subplots(figsize=(7.9, 4.35), constrained_layout=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.06)
    ax.axis("off")

    levels = [
        (0.74, "Coordinate reproduction", r"$1,\ \cos\theta,\ \sin\theta$"),
        (0.51, "Cartesian coordinates contained", r"$x,\ y,\ z$"),
        (0.28, "Affine displacement field", r"$\mathbf{u}=\mathbf{A}\mathbf{x}+\mathbf{b}$"),
    ]
    for y, heading, formula in levels:
        ax.add_patch(Rectangle((0.18, y), 0.64, 0.12, facecolor="#f3f6f9", edgecolor="0.30", linewidth=1.2))
        ax.text(0.50, y + 0.083, heading, ha="center", va="center", fontsize=10, color="0.20")
        ax.text(0.50, y + 0.035, formula, ha="center", va="center", fontsize=13, color="#1f77b4", fontweight="bold")

    for y0, y1 in ((0.74, 0.64), (0.51, 0.41), (0.28, 0.19)):
        ax.add_patch(FancyArrowPatch((0.50, y0), (0.50, y1), arrowstyle="simple", mutation_scale=17, linewidth=0.0, color="#1f77b4", alpha=0.85))

    outcomes = [
        (0.07, 0.04, 0.25, 0.12, "rigid rotation"),
        (0.375, 0.04, 0.25, 0.12, "constant strain"),
        (0.68, 0.04, 0.25, 0.12, "patch consistency"),
    ]
    for x, y, w, h, text in outcomes:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="#e8f1fb", edgecolor="#1f77b4", linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, fontweight="bold", color="#1f77b4")
    for x in (0.195, 0.50, 0.805):
        ax.add_patch(FancyArrowPatch((0.50, 0.19), (x, 0.16), arrowstyle="->", mutation_scale=12, linewidth=1.0, color="0.25"))

    ax.text(0.50, 1.025, "Proposition 1", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.text(0.50, 0.975, "circular-coordinate reproduction implies finite-element completeness checks", ha="center", va="center", fontsize=9)
    save_figure(fig, TRIG_OUT / "coordinate_to_affine_flow")


def save_trig_shape_function_surfaces() -> None:
    ri, ro = 0.55, 1.0
    angle = 0.5 * np.pi
    r = np.linspace(0.0, 1.0, 110)
    s = np.linspace(0.0, 1.0, 150)
    Rn, Sn = np.meshgrid(r, s, indexing="ij")
    N = annular_sector_trig_shape_functions(Rn, Sn, angle)
    radius = ri + (ro - ri) * Rn
    theta = angle * Sn
    X = radius * np.cos(theta)
    Y = radius * np.sin(theta)

    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8), constrained_layout=True)
    levels = np.linspace(-0.10, 1.0, 24)
    mappable = None
    for i, ax in enumerate(axes.flat):
        mappable = ax.contourf(X, Y, N[..., i], levels=levels, cmap="viridis", extend="both")
        ax.contour(X, Y, N[..., i], levels=[0, 0.25, 0.5, 0.75, 1.0], colors="white", linewidths=0.45, alpha=0.65)
        draw_sector_grid(ax, ri, ro, 0.0, angle, color="0.20", linewidth=0.65)
        ax.set_title(rf"$N_{i + 1}$")
        ax.set_aspect("equal")
        ax.axis("off")
    if mappable is not None:
        fig.colorbar(mappable, ax=axes.ravel().tolist(), shrink=0.82, label="shape-function value")
    save_figure(fig, TRIG_OUT / "trig_shape_function_surfaces")


def save_representative_shape_function() -> None:
    ri, ro = 0.55, 1.0
    angle = 0.5 * np.pi
    r = np.linspace(0.0, 1.0, 140)
    s = np.linspace(0.0, 1.0, 180)
    Rn, Sn = np.meshgrid(r, s, indexing="ij")
    N = annular_sector_trig_shape_functions(Rn, Sn, angle)[..., 3]
    radius = ri + (ro - ri) * Rn
    theta = angle * Sn
    X = radius * np.cos(theta)
    Y = radius * np.sin(theta)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), constrained_layout=True)
    ax = axes[0]
    cf = ax.contourf(X, Y, N, levels=np.linspace(-0.1, 1.0, 24), cmap="viridis", extend="both")
    ax.contour(X, Y, N, levels=[0.0, 0.25, 0.5, 0.75, 1.0], colors="white", linewidths=0.55, alpha=0.75)
    draw_sector_grid(ax, ri, ro, 0.0, angle, color="0.18", linewidth=0.7)
    ax.scatter([ro * np.cos(0.5 * angle)], [ro * np.sin(0.5 * angle)], s=42, color="white", edgecolor="0.1", zorder=5)
    ax.set_title(r"(a) Representative shape function $N_4$")
    ax.set_aspect("equal")
    ax.axis("off")

    ax = axes[1]
    ax.plot(s, annular_sector_trig_shape_functions(np.ones_like(s), s, angle)[:, 3], color="#1f77b4", label=r"outer edge")
    ax.plot(s, annular_sector_trig_shape_functions(0.5 * np.ones_like(s), s, angle)[:, 3], color="#ff7f0e", linestyle="--", label=r"mid-radius")
    ax.plot(s, annular_sector_trig_shape_functions(np.zeros_like(s), s, angle)[:, 3], color="0.45", linestyle=":", label=r"inner edge")
    ax.set_xlabel(r"$s$")
    ax.set_ylabel(r"$N_4$")
    ax.set_title("(b) Section through the angular direction")
    ax.legend(frameon=False, fontsize=8)
    clean_axes(ax, grid=True)
    fig.colorbar(cf, ax=axes[0], shrink=0.84, label=r"$N_4$")
    save_figure(fig, TRIG_OUT / "trig_representative_shape_function")


def save_trig_solid_element_3d() -> None:
    ri, ro, height = 0.55, 1.0, 0.72
    angle = 0.5 * np.pi
    natural = trig12_natural_nodes()
    physical = trig12_physical_nodes(ri, ro, angle, height)
    edges = trig12_edges()

    fig = plt.figure(figsize=(9.4, 3.65), constrained_layout=True)
    ax0 = fig.add_subplot(131)
    ax1 = fig.add_subplot(132, projection="3d")
    ax2 = fig.add_subplot(133, projection="3d")

    draw_annular_sector(ax0, ri, ro, 0.0, angle, facecolor="#f3f6f9", edgecolor="0.22", linewidth=1.1)
    draw_sector_grid(ax0, ri, ro, 0.0, angle, color="0.55", linewidth=0.75)
    theta_nodes = np.array([0.0, 0.5 * angle, angle])
    sector_nodes = []
    for th in theta_nodes:
        for radius in (ri, ro):
            sector_nodes.append((radius * np.cos(th), radius * np.sin(th)))
    sector_nodes = np.asarray(sector_nodes)
    ax0.scatter(sector_nodes[:, 0], sector_nodes[:, 1], s=38, color="#1f77b4", edgecolor="white", linewidth=0.5, zorder=4)
    ax0.text(0.54, 0.28, r"$N_{ab}=L_a(r)\Psi_b(s)$", fontsize=10, ha="center")
    ax0.text(0.55, 0.08, "6-node sector\nprototype", fontsize=10, color="#1f77b4", fontweight="bold", ha="center")
    ax0.set_title("(a) Six-node prototype")
    ax0.set_aspect("equal")
    ax0.set_xlim(-0.12, 1.10)
    ax0.set_ylim(-0.12, 1.10)
    ax0.axis("off")

    draw_trig12_box(ax1, natural, edges, node_color="#1f77b4")
    ax1.text(0.53, 0.08, 1.20, r"$N_{abc}=L_a(r)\Psi_b(s)M_c(t)$", fontsize=8.5, ha="center", bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=1.1))
    ax1.text(0.10, 0.68, 0.28, r"extrude with $M_1=1-t,\;M_2=t$", fontsize=8, ha="left", bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=1.0))
    ax1.set_title("(b) Axial tensor product")
    ax1.set_xlabel(r"$r$")
    ax1.set_ylabel(r"$s$")
    ax1.set_zlabel(r"$t$")
    ax1.set_xticks([0.0, 1.0])
    ax1.set_yticks([0.0, 0.5, 1.0])
    ax1.set_zticks([0.0, 1.0])
    ax1.set_box_aspect((1, 1, 0.85))
    ax1.view_init(elev=23, azim=-56)

    draw_annular_sector_solid(ax2, ri, ro, 0.0, angle, 0.0, height, face_alpha=0.20)
    draw_edges_3d(ax2, physical, edges, color="0.15", linewidth=1.25)
    ax2.scatter(physical[:, 0], physical[:, 1], physical[:, 2], s=30, color="#1f77b4", edgecolor="white", linewidth=0.5, depthshade=False)
    ax2.text(0.08, 0.18, height + 0.04, "physical\nsolid sector", fontsize=8, ha="center", color="#1f77b4", fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.0))
    ax2.set_title("(c) Twelve-node solid")
    ax2.set_xlabel("$x$ [m]")
    ax2.set_ylabel("$y$ [m]")
    ax2.set_zlabel("$z$ [m]")
    ax2.set_xticks([0.0, 0.5, 1.0])
    ax2.set_yticks([0.0, 0.5, 1.0])
    ax2.set_zticks([0.0, height])
    ax2.set_box_aspect((1, 1, 0.55))
    ax2.view_init(elev=24, azim=-55)
    save_figure(fig, TRIG_OUT / "trig_solid_element_3d")


def save_affine_completeness_demo() -> None:
    ri, ro = 0.5, 1.0
    angle = 0.5 * np.pi
    height = 0.25
    target = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])
    r_grid = np.linspace(0.03, 0.97, 72)
    s_grid = np.linspace(0.02, 0.98, 90)
    Rg, Sg = np.meshgrid(r_grid, s_grid, indexing="ij")
    radius = ri + (ro - ri) * Rg
    theta = angle * Sg
    X = radius * np.cos(theta)
    Y = radius * np.sin(theta)

    p_mesh = annular_sector_solid_mesh(ri, ro, height, 1, 1, 1, theta_start=0.0, theta_end=angle)
    p_coords = p_mesh.nodes[p_mesh.elements[0]]
    p_geom = AnnularSectorSolidGeometry.from_nodes(np.array([0.0, 0.0]), p_coords)
    t_mesh = annular_sector_trig_solid_mesh(ri, ro, height, 1, 1, 1, theta_start=0.0, theta_end=angle)
    t_coords = t_mesh.nodes[t_mesh.elements[0]]
    t_geom = AnnularSectorTrigSolidGeometry.from_nodes(np.array([0.0, 0.0]), t_coords)

    p_rot_u = rigid_rotation_z(p_coords)
    t_rot_u = rigid_rotation_z(t_coords)
    p_patch_u = constant_strain_displacement(p_coords, target)
    t_patch_u = constant_strain_displacement(t_coords, target)

    fields = [
        strain_error_field("proposed8", p_geom, p_coords, p_rot_u, None, Rg, Sg),
        strain_error_field("trig12", t_geom, t_coords, t_rot_u, None, Rg, Sg),
        strain_error_field("proposed8", p_geom, p_coords, p_patch_u, target, Rg, Sg),
        strain_error_field("trig12", t_geom, t_coords, t_patch_u, target, Rg, Sg),
    ]
    titles = [
        "(a) proposed8 rigid rotation",
        "(b) trig12 rigid rotation",
        "(c) proposed8 constant strain",
        "(d) trig12 constant strain",
    ]
    diagnostics = {row["element"]: row for row in read_csv(TRIG_OUT / "single_element_diagnostics.csv")}
    callouts = [
        rf"$E_b^{{rot}}={diagnostics['proposed8']['rotation_energy']:.1e}$",
        rf"$E_b^{{rot}}={diagnostics['trig12']['rotation_energy']:.1e}$",
        rf"$e_{{patch}}={diagnostics['proposed8']['patch_error']:.1e}$",
        rf"$e_{{patch}}={diagnostics['trig12']['patch_error']:.1e}$",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    positive = np.concatenate([field[field > 0.0] for field in fields if np.any(field > 0.0)])
    vmin = max(float(np.min(positive)), 1.0e-18)
    vmax = max(float(np.max(positive)), 1.0e-1)
    levels = np.logspace(np.log10(vmin), np.log10(vmax), 22)
    for ax, field, title in zip(axes.flat, fields, titles):
        cf = ax.contourf(X, Y, np.maximum(field, vmin), levels=levels, norm="log", cmap="magma")
        draw_sector_grid(ax, ri, ro, 0.0, angle, color="white", linewidth=0.45, alpha=0.55)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.axis("off")
    for ax, text in zip(axes.flat, callouts):
        ax.text(0.05, 0.07, text, transform=ax.transAxes, color="white", fontsize=10, fontweight="bold", bbox=dict(facecolor="0.05", alpha=0.55, edgecolor="none", pad=3.0))
    panel_labels = [
        (axes[0, 0], "fails\nrigid rotation"),
        (axes[1, 0], "fails\npatch"),
        (axes[0, 1], "passes\nrigid rotation"),
        (axes[1, 1], "passes\npatch"),
    ]
    for ax, text in panel_labels:
        ax.text(
            0.08,
            0.76,
            text,
            transform=ax.transAxes,
            color="0.12",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=2.0),
            clip_on=False,
        )
    fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.84, label="relative strain error")
    save_figure(fig, TRIG_OUT / "affine_completeness_demo")


def save_quadrature_points_figure() -> None:
    points, _ = np.polynomial.legendre.leggauss(4)
    points = 0.5 * (points + 1.0)

    fig = plt.figure(figsize=(7.2, 3.25), constrained_layout=True)
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    cube_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    cube = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=float,
    )
    draw_edges_3d(ax1, cube, cube_edges, color="0.25", linewidth=1.0)
    R, S, T = np.meshgrid(points, points, points, indexing="ij")
    ax1.scatter(R.ravel(), S.ravel(), T.ravel(), s=16, color="#1f77b4", depthshade=False)
    ax1.set_xlabel("$r$")
    ax1.set_ylabel("$s$")
    ax1.set_zlabel("$t$")
    ax1.set_title(r"(a) Stiffness rule: $4\times4\times4$")
    ax1.set_box_aspect((1, 1, 0.9))
    ax1.view_init(elev=23, azim=-55)

    face = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=float)
    ax2.add_collection3d(Poly3DCollection([face], facecolor="#f3f4f6", edgecolor="0.25", linewidth=1.0, alpha=0.9))
    S2, T2 = np.meshgrid(points, points, indexing="ij")
    ax2.scatter(np.zeros_like(S2).ravel(), S2.ravel(), T2.ravel(), s=24, color="#d62728", depthshade=False)
    ax2.text(0, 0.48, -0.12, r"inner pressure surface $r=0$", ha="center", fontsize=9)
    ax2.set_xlabel("$r$")
    ax2.set_ylabel("$s$")
    ax2.set_zlabel("$t$")
    ax2.set_title(r"(b) Pressure rule: $4\times4$")
    ax2.set_xlim(-0.10, 0.45)
    ax2.set_ylim(0, 1)
    ax2.set_zlim(0, 1)
    ax2.set_box_aspect((0.45, 1, 0.9))
    ax2.view_init(elev=23, azim=-55)
    save_figure(fig, TRIG_OUT / "quadrature_points_trig12")


def save_lame_benchmark_setup() -> None:
    ri, ro, h = 0.5, 1.0, 0.25
    fig = plt.figure(figsize=(7.7, 3.65), constrained_layout=True)
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122, projection="3d")

    draw_annular_sector(ax1, ri, ro, 0.0, 0.5 * np.pi, facecolor="#f2f5f8", edgecolor="0.18", linewidth=1.2)
    pressure_arrows_2d(ax1, ri, 0.0, 0.5 * np.pi, color="#d62728")
    ax1.plot([ri, ro], [0, 0], color="0.2", linewidth=1.2)
    ax1.plot([0, 0], [ri, ro], color="0.2", linewidth=1.2)
    ax1.text(0.76, -0.08, r"$u_y=0$", ha="center", va="top")
    ax1.text(-0.08, 0.76, r"$u_x=0$", ha="right", va="center", rotation=90)
    ax1.text(0.29, 0.20, r"$p_i$", color="#d62728")
    ax1.annotate(r"$R_i$", xy=(ri, 0.0), xytext=(0.32, -0.16), arrowprops=dict(arrowstyle="<->", linewidth=0.8), ha="center")
    ax1.annotate(r"$R_o$", xy=(ro / np.sqrt(2), ro / np.sqrt(2)), xytext=(0.58, 0.88), arrowprops=dict(arrowstyle="<->", linewidth=0.8), ha="center")
    ax1.text(0.08, 1.03, "plane strain: $u_z=0$", fontsize=9)
    ax1.set_title("(a) Geometry, load, and symmetry")
    ax1.set_aspect("equal")
    ax1.set_xlim(-0.18, 1.12)
    ax1.set_ylim(-0.20, 1.12)
    ax1.axis("off")

    draw_annular_sector_solid(ax2, ri, ro, 0.0, 0.5 * np.pi, 0.0, h, face_alpha=0.18)
    pressure_arrows_3d(ax2, ri, h, 0.0, 0.5 * np.pi, color="#d62728")
    add_symmetry_plane(ax2, 0.0, ri, ro, h, "#9ecae1", r"$u_y=0$")
    add_symmetry_plane(ax2, 0.5 * np.pi, ri, ro, h, "#fdae6b", r"$u_x=0$")
    ax2.set_title("(b) Quarter-cylinder model")
    ax2.set_xlabel("$x$ [m]")
    ax2.set_ylabel("$y$ [m]")
    ax2.set_zlabel("$z$ [m]")
    ax2.set_box_aspect((1, 1, 0.38))
    ax2.view_init(elev=24, azim=-55)
    save_figure(fig, OUT / "lame_benchmark_setup")


def save_lame_error_panels() -> None:
    rows = read_csv(TRIG_OUT / "lame_candidate_comparison.csv")
    metrics = [
        ("displacement_error", r"$e_u$", "lame_error_radial_displacement", "(a) Radial displacement error"),
        ("sigma_theta_error", r"$e_\theta$", "lame_error_hoop_stress", "(b) Hoop stress error"),
        ("von_mises_error", r"$e_{vm}$", "lame_error_von_mises", "(c) von Mises stress error"),
    ]
    for key, ylabel, name, title in metrics:
        fig, ax = plt.subplots(figsize=(3.65, 3.05), constrained_layout=True)
        for element in ELEMENT_ORDER:
            data = sorted([row for row in rows if row["element"] == element], key=lambda row: row["dof"])
            style = ELEMENT_STYLES[element].copy()
            ax.plot([row["dof"] for row in data], [row[key] for row in data], **style)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("total displacement DOF")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        format_log_axes(ax)
        ax.legend(frameon=False, loc="best")
        save_figure(fig, TRIG_OUT / name)

    # Keep the old grouped filename available for existing references.
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 3.0), constrained_layout=True)
    for ax, (key, ylabel, _, title) in zip(axes, metrics):
        for element in ELEMENT_ORDER:
            data = sorted([row for row in rows if row["element"] == element], key=lambda row: row["dof"])
            style = ELEMENT_STYLES[element].copy()
            ax.plot([row["dof"] for row in data], [row[key] for row in data], **style)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("DOF")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        format_log_axes(ax)
    axes[0].legend(frameon=False, loc="best")
    radial_rows = read_radial_rows(TRIG_OUT / "trig_radial_spot_table.tex")
    inset = axes[2].inset_axes([0.47, 0.52, 0.47, 0.38])
    inset.plot(
        [row["radial"] for row in radial_rows],
        [row["evm"] for row in radial_rows],
        color=ELEMENT_STYLES["trig12"]["color"],
        marker="D",
        linewidth=1.2,
        markersize=3.2,
    )
    inset.set_xscale("log", base=2)
    inset.set_yscale("log")
    inset.set_title("radial refinement", fontsize=7)
    inset.tick_params(axis="both", labelsize=6, length=2)
    inset.grid(True, which="major", linewidth=0.25, color="0.84")
    for spine in ("top", "right"):
        inset.spines[spine].set_visible(False)
    save_figure(fig, TRIG_OUT / "lame_candidate_comparison")


def save_trig_radial_refinement() -> None:
    rows = read_radial_rows(TRIG_OUT / "trig_radial_spot_table.tex")
    fig, ax = plt.subplots(figsize=(3.9, 3.15), constrained_layout=True)
    ax.plot([row["radial"] for row in rows], [row["eu"] for row in rows], color="#1f77b4", marker="o", label=r"$e_u$")
    ax.plot([row["radial"] for row in rows], [row["etheta"] for row in rows], color="#ff7f0e", marker="s", label=r"$e_\theta$")
    ax.plot([row["radial"] for row in rows], [row["evm"] for row in rows], color="#d62728", marker="D", label=r"$e_{vm}$")
    x0, x1 = rows[1]["radial"], rows[-1]["radial"]
    y0 = 2.5e-3
    ax.plot([x0, x1], [y0, y0 * (x1 / x0) ** -1], color="0.35", linestyle="--", linewidth=1.2, label=r"ref. $O(h)$")
    ax.plot([x0, x1], [0.8 * y0, 0.8 * y0 * (x1 / x0) ** -2], color="0.55", linestyle=":", linewidth=1.4, label=r"ref. $O(h^2)$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("radial divisions")
    ax.set_ylabel("relative RMS error")
    ax.set_title("Radial refinement, one sector")
    format_log_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, TRIG_OUT / "trig_radial_refinement")


def save_finite_length_setup() -> None:
    ri, ro, h = 0.5, 1.0, 1.0
    fig = plt.figure(figsize=(7.6, 3.6), constrained_layout=True)
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122, projection="3d")

    ax1.add_patch(Rectangle((ri, 0), ro - ri, h, facecolor="#f2f5f8", edgecolor="0.2", linewidth=1.2))
    for z in np.linspace(0.15, 0.85, 5):
        ax1.arrow(ri - 0.12, z, 0.09, 0.0, width=0.004, head_width=0.035, head_length=0.025, color="#d62728", length_includes_head=True)
    ax1.text(ri - 0.15, 0.5, "$p_i$", color="#d62728", ha="right", va="center")
    ax1.text(0.75, 1.04, "traction-free end", ha="center")
    ax1.text(0.75, 0.04, "traction-free end", ha="center", va="bottom", fontsize=9)
    ax1.annotate("axial anchor", xy=(ri, 0.0), xytext=(0.45, -0.10), arrowprops=dict(arrowstyle="->", linewidth=0.8), ha="center", va="top", fontsize=9)
    ax1.text(1.04, 0.5, "symmetry\nplanes", va="center")
    ax1.set_xlim(0.28, 1.25)
    ax1.set_ylim(-0.22, 1.14)
    ax1.set_xlabel("radius [m]")
    ax1.set_ylabel("$z$ [m]")
    ax1.set_title("(a) Boundary conditions")
    clean_axes(ax1)

    draw_quarter_mesh_3d(ax2, ri, ro, h, radial_divisions=4, angular_divisions=8, axial_divisions=4)
    pressure_arrows_3d(ax2, ri, h, 0.0, 0.5 * np.pi, color="#d62728")
    add_symmetry_plane(ax2, 0.0, ri, ro, h, "#9ecae1", "")
    add_symmetry_plane(ax2, 0.5 * np.pi, ri, ro, h, "#fdae6b", "")
    anchor = np.array([ri, 0.0, 0.0])
    ax2.scatter([anchor[0]], [anchor[1]], [anchor[2]], marker="s", s=52, color="#d62728", depthshade=False)
    ax2.text(anchor[0], anchor[1], -0.13, "axial anchor", color="#d62728", fontsize=8)
    ax2.set_title("(b) Mesh and pressure loading")
    ax2.set_xlabel("$x$ [m]")
    ax2.set_ylabel("$y$ [m]")
    ax2.set_zlabel("$z$ [m]")
    ax2.set_box_aspect((1, 1, 1.15))
    ax2.view_init(elev=24, azim=-55)
    save_figure(fig, ADD_OUT / "finite_length_mesh_bc_load")


def save_finite_length_error_plot() -> None:
    rows = read_csv(ADD_OUT / "finite_length_end_effect_benchmark_results.csv")
    save_error_pair_plot(rows, ADD_OUT / "finite_length_error_vs_dof", "Finite-length benchmark")


def save_pressure_patch_error_plot() -> None:
    rows = read_csv(ADD_OUT / "partial_pressure_benchmark_results.csv")
    save_error_pair_plot(rows, ADD_OUT / "partial_pressure_error_vs_dof", "Pressure-patch benchmark")


def save_error_pair_plot(rows: list[dict], out_base: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.05), constrained_layout=True)
    for ax, key, ylabel in (
        (axes[0], "relative_strain_energy_error", r"relative energy error"),
        (axes[1], "relative_nodal_displacement_error", r"relative displacement error"),
    ):
        for element in ELEMENT_ORDER:
            data = sorted([row for row in rows if row["element"] == element and row[key] > 0], key=lambda row: row["dof"])
            style = ELEMENT_STYLES[element].copy()
            ax.plot([row["dof"] for row in data], [row[key] for row in data], **style)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("total displacement DOF")
        ax.set_ylabel(ylabel)
        format_log_axes(ax)
    axes[0].legend(frameon=False, loc="best")
    axes[0].set_title("(a) Energy")
    axes[1].set_title("(b) Displacement")
    fig.suptitle(title, fontsize=11)
    save_figure(fig, out_base)


def save_finite_length_ur_plot() -> None:
    rows = read_csv(ADD_OUT / "finite_length_ur_vs_z.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.05), constrained_layout=True)
    order = ("H20 reference", "proposed8", "trig12", "H8", "H20")
    styles = {
        "H20 reference": {"color": "black", "linewidth": 2.8, "marker": None, "label": "H20 ref."},
        **{k: {**ELEMENT_STYLES[k], "linewidth": 2.0} for k in ELEMENT_ORDER},
    }
    for ax, radius_label in zip(axes, ("inner", "outer")):
        for element in order:
            data = sorted([row for row in rows if row["radius_label"] == radius_label and row["element"] == element], key=lambda row: row["z"])
            if not data:
                continue
            style = styles[element].copy()
            ax.plot([row["z"] for row in data], [row["radial_displacement"] * 1.0e6 for row in data], **style)
        ax.set_xlabel("$z$ [m]")
        ax.set_ylabel(r"$u_R$ [$\mu$m]")
        ax.set_title(f"({ 'a' if radius_label == 'inner' else 'b' }) {radius_label} surface")
        clean_axes(ax, grid=True)
    axes[0].legend(frameon=False, loc="best", fontsize=8)
    save_figure(fig, ADD_OUT / "finite_length_ur_vs_z")


def save_pressure_patch_geometry() -> None:
    ri, ro = 0.5, 1.0
    theta = np.linspace(0.0, 2.0 * np.pi, 721)
    theta_center = 0.5 * np.pi
    half_width = np.pi / 8.0
    fig, ax = plt.subplots(figsize=(4.6, 4.35), constrained_layout=True)
    ax.add_patch(Wedge((0, 0), ro, 0, 360, width=ro - ri, facecolor="#f3f4f6", edgecolor="0.22", linewidth=1.1))
    for radius in np.linspace(ri, ro, 5):
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="0.72", linewidth=0.6)
    for t in np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False):
        ax.plot([ri * np.cos(t), ro * np.cos(t)], [ri * np.sin(t), ro * np.sin(t)], color="0.82", linewidth=0.45)
    for center in (theta_center, theta_center + np.pi):
        patch = np.linspace(center - half_width, center + half_width, 100)
        xy_outer = np.column_stack([ro * np.cos(patch), ro * np.sin(patch)])
        xy_inner = np.column_stack([ri * np.cos(patch[::-1]), ri * np.sin(patch[::-1])])
        ax.add_patch(Polygon(np.vstack([xy_outer, xy_inner]), closed=True, facecolor="#ff7f0e", edgecolor="none", alpha=0.34))
        for t in np.linspace(center - 0.70 * half_width, center + 0.70 * half_width, 7):
            ax.arrow(ri * np.cos(t), ri * np.sin(t), 0.16 * np.cos(t), 0.16 * np.sin(t), width=0.008, head_width=0.045, head_length=0.045, color="#d62728", length_includes_head=True)
    for x, y, label in ((ri, 0, "fixed point"), (0, ri, ""), (ro, 0, "")):
        ax.scatter([x], [y], marker="s", s=50, color="#d62728", zorder=5)
    ax.text(-0.75, 0.92, "pressure\npatch", color="#d62728", ha="center")
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel("$y$ [m]")
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_title("Self-equilibrated pressure patches")
    clean_axes(ax)
    save_figure(fig, ADD_OUT / "partial_pressure_mesh_bc_load")


def save_pressure_distribution() -> None:
    rows = read_csv(ADD_OUT / "partial_pressure_distribution.csv")
    fig, ax = plt.subplots(figsize=(4.45, 2.8), constrained_layout=True)
    ax.plot([row["theta_deg"] for row in rows], [row["pressure"] / 1.0e6 for row in rows], color="#d62728", linewidth=2.4)
    ax.fill_between([row["theta_deg"] for row in rows], [row["pressure"] / 1.0e6 for row in rows], color="#ff7f0e", alpha=0.20)
    ax.set_xlabel(r"$\theta$ [deg]")
    ax.set_ylabel("pressure [MPa]")
    ax.set_xlim(0, 360)
    ax.set_ylim(bottom=0)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_title("Smooth double pressure patch")
    clean_axes(ax, grid=True)
    save_figure(fig, ADD_OUT / "partial_pressure_distribution")


def save_elliptic_sector_figure() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
    draw_elliptic_sector_panel(axes[0], 0.55, 0.55, 1.0, 1.0, "(a) Circular limit", annotate=False)
    draw_elliptic_sector_panel(axes[1], 0.55, 0.32, 1.0, 0.58, "(b) Homothetic elliptic sector", annotate=True)
    save_figure(fig, ELLIPTIC_OUT / "elliptic_sector_geometry")


def save_transition_element_figure() -> None:
    fig, ax = plt.subplots(figsize=(6.9, 3.25), constrained_layout=True)
    trig = np.array([[0.0, 0.0], [0.0, 0.5], [0.0, 1.0]])
    lin = np.array([[1.0, 0.0], [1.0, 1.0]])
    poly = np.array([trig[0], lin[0], lin[1], trig[2]])
    ax.add_patch(Polygon(poly, closed=True, facecolor="#edf2f7", edgecolor="0.25", linewidth=1.2))
    ax.plot(trig[:, 0], trig[:, 1], color="#1f77b4", linewidth=2.4, marker="D")
    ax.plot(lin[:, 0], lin[:, 1], color="#ff7f0e", linewidth=2.4, marker="s")
    for a, b in ((trig[0], lin[0]), (trig[2], lin[1]), (trig[1], [0.52, 0.50])):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="0.55", linestyle="--", linewidth=1.0)
    ax.scatter([0.52], [0.50], color="#1f77b4", marker="D", s=40, zorder=5)
    ax.text(0.50, 0.64, "transition10\nblend", ha="center", va="center", fontsize=10)
    ax.text(0.0, 1.10, "trig face\n3 angular nodes", color="#1f77b4", ha="center", va="bottom", fontsize=9)
    ax.text(1.0, 1.10, "H8 face\n2 angular nodes", color="#ff7f0e", ha="center", va="bottom", fontsize=9)
    ax.annotate("trig12 region", xy=(0.0, 0.5), xytext=(-0.26, 0.50), arrowprops=dict(arrowstyle="->", linewidth=0.8), ha="right", va="center", fontsize=9)
    ax.annotate("H8 region", xy=(1.0, 0.5), xytext=(1.24, 0.50), arrowprops=dict(arrowstyle="->", linewidth=0.8), ha="left", va="center", fontsize=9)
    ax.annotate(r"$\xi$", xy=(0.92, -0.07), xytext=(0.10, -0.07), arrowprops=dict(arrowstyle="->", linewidth=0.8), ha="center", va="center")
    ax.annotate(r"$s$", xy=(-0.08, 0.92), xytext=(-0.08, 0.10), arrowprops=dict(arrowstyle="->", linewidth=0.8), ha="center", va="center")
    ax.set_xlim(-0.38, 1.36)
    ax.set_ylim(-0.16, 1.26)
    ax.set_aspect("equal")
    ax.set_title("Trig-to-H8 transition element concept")
    ax.axis("off")
    save_figure(fig, TRANSITION_OUT / "transition_element_geometry")


def save_center_cell_figure() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    for ax, title, ztext in zip(axes, ("(a) Center-filled 2D cells", "(b) Six-node collapsed solid"), ("", "extruded in $z$")):
        for k in range(4):
            ts = k * np.pi / 8
            te = (k + 1) * np.pi / 8
            draw_sector_triangle(ax, 0.0, 1.0, ts, te, facecolor="#f3f4f6", edgecolor="0.25")
        ax.scatter([0], [0], s=42, color="#d62728", zorder=5)
        ax.text(0.05, 0.05, "center axis" if ztext else "center node", color="#d62728", fontsize=9)
        if ztext:
            ax.text(0.60, 0.52, ztext, fontsize=10)
            ax.arrow(0.48, 0.42, 0.0, 0.22, width=0.004, head_width=0.030, color="0.2")
        ax.set_aspect("equal")
        ax.set_xlim(-0.10, 1.12)
        ax.set_ylim(-0.10, 0.92)
        ax.axis("off")
        ax.set_title(title)
    save_figure(fig, OUT / "center_sector_mesh_demo")


# --- helper functions -----------------------------------------------------


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = []
        for row in csv.DictReader(f):
            converted = {}
            for key, value in row.items():
                try:
                    converted[key] = float(value)
                except ValueError:
                    converted[key] = value
            rows.append(converted)
        return rows


def read_radial_rows(path: Path) -> list[dict[str, float]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "&" not in line or "\\times" not in line:
            continue
        parts = [part.strip().replace("\\\\", "") for part in line.split("&")]
        if len(parts) < 5:
            continue
        rows.append(
            {
                "radial": float(parts[0]),
                "eu": parse_latex_sci(parts[2]),
                "etheta": parse_latex_sci(parts[3]),
                "evm": parse_latex_sci(parts[4]),
            }
        )
    return rows


def parse_latex_sci(text: str) -> float:
    clean = text.replace("$", "").replace("{", "").replace("}", "")
    mantissa, exponent = clean.split("\\times10^")
    return float(mantissa) * 10.0 ** float(exponent)


def draw_annular_sector(ax, ri: float, ro: float, ts: float, te: float, **kwargs) -> None:
    ax.add_patch(Wedge((0.0, 0.0), ro, np.degrees(ts), np.degrees(te), width=ro - ri, **kwargs))


def draw_sector_grid(ax, ri: float, ro: float, ts: float, te: float, **kwargs) -> None:
    theta = np.linspace(ts, te, 160)
    for radius in (ri, ro):
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), **kwargs)
    for th in (ts, 0.5 * (ts + te), te):
        ax.plot([ri * np.cos(th), ro * np.cos(th)], [ri * np.sin(th), ro * np.sin(th)], **kwargs)


def linear_reproduction(s: np.ndarray, theta_nodes: np.ndarray, component: str) -> np.ndarray:
    values = np.cos(theta_nodes) if component == "cos" else np.sin(theta_nodes)
    return (1.0 - s) * values[0] + s * values[1]


def poly_basis(s: np.ndarray) -> np.ndarray:
    return np.stack([2.0 * (s - 0.5) * (s - 1.0), 4.0 * s * (1.0 - s), 2.0 * s * (s - 0.5)], axis=-1)


def poly_reproduction(s: np.ndarray, theta_nodes: np.ndarray, component: str) -> np.ndarray:
    values = np.cos(theta_nodes) if component == "cos" else np.sin(theta_nodes)
    return poly_basis(s) @ values


def trig_reproduction(s: np.ndarray, angle: float, theta_nodes: np.ndarray, component: str) -> np.ndarray:
    values = np.cos(theta_nodes) if component == "cos" else np.sin(theta_nodes)
    return trig_angular_shape_functions(s, angle) @ values


def trig12_natural_nodes() -> np.ndarray:
    nodes = []
    for t in (0.0, 1.0):
        for s in (0.0, 0.5, 1.0):
            for r in (0.0, 1.0):
                nodes.append((r, s, t))
    return np.asarray(nodes, dtype=float)


def trig12_physical_nodes(ri: float, ro: float, angle: float, height: float) -> np.ndarray:
    nodes = []
    for t in (0.0, 1.0):
        z = height * t
        for s in (0.0, 0.5, 1.0):
            theta = angle * s
            for radius in (ri, ro):
                nodes.append((radius * np.cos(theta), radius * np.sin(theta), z))
    return np.asarray(nodes, dtype=float)


def trig12_edges() -> list[tuple[int, int]]:
    return [
        (0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11),
        (0, 2), (2, 4), (1, 3), (3, 5), (6, 8), (8, 10), (7, 9), (9, 11),
        (0, 6), (1, 7), (2, 8), (3, 9), (4, 10), (5, 11),
    ]


def draw_edges_3d(ax, points: np.ndarray, edges: list[tuple[int, int]], **kwargs) -> None:
    ax.add_collection3d(Line3DCollection([[points[i], points[j]] for i, j in edges], **kwargs))


def draw_trig12_box(ax, nodes: np.ndarray, edges: list[tuple[int, int]], node_color: str) -> None:
    draw_edges_3d(ax, nodes, edges, color="0.18", linewidth=1.2)
    ax.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], s=28, color=node_color, edgecolor="white", linewidth=0.5, depthshade=False)
    for i, p in enumerate(nodes, 1):
        ax.text(p[0] + 0.025, p[1] + 0.025, p[2] + 0.025, str(i), fontsize=8)


def draw_annular_sector_solid(ax, ri: float, ro: float, ts: float, te: float, zb: float, zt: float, face_alpha: float) -> None:
    theta = np.linspace(ts, te, 50)
    z = np.linspace(zb, zt, 8)
    T, Z = np.meshgrid(theta, z)
    for radius, color in ((ri, "#9ecae1"), (ro, "#c6dbef")):
        ax.plot_surface(radius * np.cos(T), radius * np.sin(T), Z, color=color, alpha=face_alpha, edgecolor="none", shade=False)
    for th, color in ((ts, "#fdd0a2"), (te, "#fdd0a2")):
        rr = np.linspace(ri, ro, 8)
        R, Z2 = np.meshgrid(rr, z)
        ax.plot_surface(R * np.cos(th), R * np.sin(th), Z2, color=color, alpha=face_alpha, edgecolor="none", shade=False)
    # edge lines
    for zval in (zb, zt):
        for radius in (ri, ro):
            ax.plot(radius * np.cos(theta), radius * np.sin(theta), np.full_like(theta, zval), color="0.18", linewidth=1.0)
        for th in (ts, te):
            ax.plot([ri * np.cos(th), ro * np.cos(th)], [ri * np.sin(th), ro * np.sin(th)], [zval, zval], color="0.18", linewidth=1.0)
    for radius in (ri, ro):
        for th in (ts, te):
            ax.plot([radius * np.cos(th)] * 2, [radius * np.sin(th)] * 2, [zb, zt], color="0.18", linewidth=1.0)


def pressure_arrows_2d(ax, ri: float, ts: float, te: float, color: str) -> None:
    for th in np.linspace(ts + 0.14, te - 0.14, 7):
        ax.arrow(ri * np.cos(th), ri * np.sin(th), 0.13 * np.cos(th), 0.13 * np.sin(th), width=0.006, head_width=0.035, head_length=0.040, color=color, length_includes_head=True)


def pressure_arrows_3d(ax, ri: float, height: float, ts: float, te: float, color: str) -> None:
    for th in np.linspace(ts + 0.20, te - 0.20, 4):
        for z in np.linspace(0.20 * height, 0.78 * height, 3):
            ax.quiver(ri * np.cos(th), ri * np.sin(th), z, 0.14 * np.cos(th), 0.14 * np.sin(th), 0.0, color=color, arrow_length_ratio=0.25, linewidth=1.0)


def add_symmetry_plane(ax, theta: float, ri: float, ro: float, h: float, color: str, label: str) -> None:
    rr, zz = np.meshgrid(np.array([ri, ro]), np.array([0.0, h]))
    ax.plot_surface(rr * np.cos(theta), rr * np.sin(theta), zz, color=color, alpha=0.16, edgecolor="none", shade=False)
    if label:
        ax.text(ro * np.cos(theta), ro * np.sin(theta), 0.55 * h, label, color="0.25", fontsize=8)


def draw_quarter_mesh_3d(ax, ri: float, ro: float, h: float, radial_divisions: int, angular_divisions: int, axial_divisions: int) -> None:
    radii = np.linspace(ri, ro, radial_divisions + 1)
    theta_values = np.linspace(0.0, 0.5 * np.pi, angular_divisions + 1)
    z_values = np.linspace(0.0, h, axial_divisions + 1)
    for radius in radii:
        for z in z_values:
            ax.plot(radius * np.cos(theta_values), radius * np.sin(theta_values), np.full_like(theta_values, z), color="0.55", linewidth=0.65)
    for radius in radii:
        for th in theta_values:
            ax.plot([radius * np.cos(th)] * 2, [radius * np.sin(th)] * 2, [0.0, h], color="0.72", linewidth=0.45)
    for z in z_values:
        for th in theta_values:
            ax.plot([ri * np.cos(th), ro * np.cos(th)], [ri * np.sin(th), ro * np.sin(th)], [z, z], color="0.72", linewidth=0.45)


def rigid_rotation_z(nodes: np.ndarray) -> np.ndarray:
    u = np.zeros_like(nodes)
    u[:, 0] = -nodes[:, 1]
    u[:, 1] = nodes[:, 0]
    return u


def constant_strain_displacement(nodes: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, ezz, gxy, gyz, gzx = strain
    x, y, z = nodes[:, 0], nodes[:, 1], nodes[:, 2]
    u = np.zeros_like(nodes)
    u[:, 0] = exx * x + 0.5 * gxy * y + 0.5 * gzx * z
    u[:, 1] = eyy * y + 0.5 * gxy * x + 0.5 * gyz * z
    u[:, 2] = ezz * z + 0.5 * gyz * y + 0.5 * gzx * x
    return u


def strain_error_field(element: str, geometry, coords: np.ndarray, u: np.ndarray, target: np.ndarray | None, Rg: np.ndarray, Sg: np.ndarray) -> np.ndarray:
    values = np.zeros_like(Rg)
    scale = 1.0 if target is None else max(float(np.linalg.norm(target)), 1.0e-30)
    for i in range(Rg.shape[0]):
        for j in range(Rg.shape[1]):
            r = float(Rg[i, j])
            s = float(Sg[i, j])
            if element == "proposed8":
                B, _ = annular_sector_solid_B_matrix(r, s, 0.5, geometry)
            else:
                B, _ = annular_sector_trig_solid_B_matrix(r, s, 0.5, geometry, coords)
            strain = B @ u.reshape(-1)
            if target is None:
                values[i, j] = np.linalg.norm(strain)
            else:
                values[i, j] = np.linalg.norm(strain - target) / scale
    return values


def draw_elliptic_sector_panel(ax, ai: float, bi: float, ao: float, bo: float, title: str, annotate: bool) -> None:
    theta = np.linspace(0.0, 0.5 * np.pi, 160)
    outer = np.column_stack([ao * np.cos(theta), bo * np.sin(theta)])
    inner = np.column_stack([ai * np.cos(theta[::-1]), bi * np.sin(theta[::-1])])
    ax.add_patch(Polygon(np.vstack([outer, inner]), closed=True, facecolor="#f3f4f6", edgecolor="0.2", linewidth=1.2))
    ax.plot(ai * np.cos(theta), bi * np.sin(theta), color="#1f77b4", linewidth=1.6)
    ax.plot(ao * np.cos(theta), bo * np.sin(theta), color="#1f77b4", linewidth=1.6)
    for th in (0.0, 0.25 * np.pi, 0.5 * np.pi):
        ax.plot([ai * np.cos(th), ao * np.cos(th)], [bi * np.sin(th), bo * np.sin(th)], color="0.55", linewidth=0.8)
    if annotate:
        ax.annotate(r"$a_i$", xy=(ai, 0), xytext=(0.25, -0.17), arrowprops=dict(arrowstyle="<->", linewidth=0.8), ha="center")
        ax.annotate(r"$a_o$", xy=(ao, 0), xytext=(0.73, -0.25), arrowprops=dict(arrowstyle="<->", linewidth=0.8), ha="center")
        ax.annotate(r"$b_i$", xy=(0, bi), xytext=(-0.22, 0.22), arrowprops=dict(arrowstyle="<->", linewidth=0.8), ha="center")
        ax.annotate(r"$b_o$", xy=(0, bo), xytext=(-0.28, 0.52), arrowprops=dict(arrowstyle="<->", linewidth=0.8), ha="center")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlim(-0.35, 1.12)
    ax.set_ylim(-0.35, 1.05)
    ax.axis("off")


def draw_sector_triangle(ax, center_radius: float, ro: float, ts: float, te: float, **kwargs) -> None:
    theta = np.linspace(ts, te, 50)
    pts = np.vstack([[0.0, 0.0], np.column_stack([ro * np.cos(theta), ro * np.sin(theta)])])
    ax.add_patch(Polygon(pts, closed=True, **kwargs))


if __name__ == "__main__":
    main()
