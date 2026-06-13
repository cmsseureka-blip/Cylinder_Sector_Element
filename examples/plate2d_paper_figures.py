from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorGeometry,
    annular_sector_physical_coordinates,
    annular_sector_shape_functions,
)


def main() -> None:
    save_mapping_figure()
    save_shape_function_figure()
    save_shape_function_surface_figure()


def geometry() -> AnnularSectorGeometry:
    return AnnularSectorGeometry(
        center=(0.0, 0.0),
        inner_radius=0.45,
        outer_radius=1.0,
        theta_start=np.deg2rad(12.0),
        theta_end=np.deg2rad(82.0),
    )


def save_mapping_figure() -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "annular_sector_2d_mapping.png"

    geom = geometry()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), constrained_layout=True)
    natural_ax, physical_ax = axes

    draw_natural_domain_2d(natural_ax)

    draw_boundary(physical_ax, geom, color="#111827", linewidth=2.0)
    nodes = node_coordinates(geom)
    physical_ax.scatter(nodes[:, 0], nodes[:, 1], s=48, color="#2563eb", zorder=4)
    for i, xy in enumerate(nodes, start=1):
        offset = np.array([0.035, 0.025])
        if i == 3:
            offset = np.array([-0.055, 0.035])
        physical_ax.text(
            xy[0] + offset[0],
            xy[1] + offset[1],
            f"{i}",
            fontsize=11,
            weight="bold",
        )
    mid_outer = annular_sector_physical_coordinates(np.array(1.0), np.array(0.52), geom)
    mid_inner = annular_sector_physical_coordinates(np.array(0.0), np.array(0.52), geom)
    physical_ax.annotate(
        r"$R_i + (R_o-R_i)r$",
        xy=mid_outer,
        xytext=mid_inner + np.array([0.06, 0.10]),
        arrowprops=dict(arrowstyle="->", linewidth=1.0),
        fontsize=10,
    )
    physical_ax.text(0.28, 1.02, r"$\theta_s+\Delta\theta s$", fontsize=10)
    physical_ax.set_aspect("equal")
    physical_ax.set_xlabel("x")
    physical_ax.set_ylabel("y")
    physical_ax.set_title("Physical annular sector")
    physical_ax.grid(True, linewidth=0.4, alpha=0.25)
    physical_ax.set_xlim(-0.05, 1.08)
    physical_ax.set_ylim(0.05, 1.08)

    fig.suptitle("Four-node annular sector plate mapping")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"saved: {out_path}")


def save_shape_function_figure() -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "annular_sector_2d_shape_functions.png"

    geom = geometry()
    rho = np.linspace(0.0, 1.0, 90)
    eta = np.linspace(0.0, 1.0, 90)
    Rho, Eta = np.meshgrid(rho, eta, indexing="ij")
    points = annular_sector_physical_coordinates(Rho, Eta, geom)
    N = annular_sector_shape_functions(Rho, Eta)

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.0), constrained_layout=True)
    for i, ax in enumerate(axes.flat):
        artist = ax.pcolormesh(
            points[:, :, 0],
            points[:, :, 1],
            N[:, :, i],
            shading="gouraud",
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        draw_boundary(ax, geom, color="white", linewidth=1.1)
        nodes = node_coordinates(geom)
        ax.scatter(nodes[:, 0], nodes[:, 1], s=22, color="white", edgecolor="#111827", zorder=4)
        ax.set_aspect("equal")
        ax.set_title(fr"$N_{i + 1}$")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(artist, ax=axes.ravel().tolist(), shrink=0.82, label="shape-function value")
    fig.suptitle("Shape functions of the 2D annular sector element")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"saved: {out_path}")


def draw_natural_domain_2d(ax) -> None:
    natural = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            facecolor="#eff6ff",
            edgecolor="#111827",
            linewidth=2.0,
            zorder=0,
        )
    )
    for value in (0.25, 0.5, 0.75):
        ax.plot([value, value], [0.0, 1.0], color="#94a3b8", linewidth=0.7, linestyle="--", zorder=1)
        ax.plot([0.0, 1.0], [value, value], color="#94a3b8", linewidth=0.7, linestyle="--", zorder=1)
    ax.annotate("", xy=(1.05, -0.09), xytext=(0.0, -0.09), arrowprops=dict(arrowstyle="->", linewidth=1.6))
    ax.annotate("", xy=(-0.09, 1.05), xytext=(-0.09, 0.0), arrowprops=dict(arrowstyle="->", linewidth=1.6))
    ax.text(0.52, -0.18, r"$r$", fontsize=13, ha="center", va="center")
    ax.text(-0.18, 0.52, r"$s$", fontsize=13, ha="center", va="center", rotation=90)
    ax.text(0.50, 1.08, r"$0\leq r,s\leq 1$", fontsize=11, ha="center", va="bottom")
    ax.scatter(natural[:, 0], natural[:, 1], s=62, color="#2563eb", edgecolor="white", linewidth=0.9, zorder=4)
    labels = [
        ("1", r"$(0,0)$", (0.05, 0.07), "left", "bottom"),
        ("2", r"$(1,0)$", (0.95, 0.07), "right", "bottom"),
        ("3", r"$(1,1)$", (0.95, 0.93), "right", "top"),
        ("4", r"$(0,1)$", (0.05, 0.93), "left", "top"),
    ]
    for node, coords, xy, ha, va in labels:
        ax.text(xy[0], xy[1], node, fontsize=12, weight="bold", ha=ha, va=va, zorder=5)
        dy = -0.055 if va == "top" else 0.055
        ax.text(xy[0], xy[1] + dy, coords, fontsize=8.5, ha=ha, va=va, color="#475569", zorder=5)
    ax.set_xlim(-0.24, 1.16)
    ax.set_ylim(-0.24, 1.16)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(length=0, labelsize=9, colors="#475569")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")
    ax.set_title("Natural domain")


def save_shape_function_surface_figure() -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "annular_sector_2d_shape_functions_3d.png"

    geom = geometry()
    r = np.linspace(0.0, 1.0, 90)
    s = np.linspace(0.0, 1.0, 90)
    R_nat, S_nat = np.meshgrid(r, s, indexing="ij")
    points = annular_sector_physical_coordinates(R_nat, S_nat, geom)
    N = annular_sector_shape_functions(R_nat, S_nat)

    fig = plt.figure(figsize=(10.2, 8.0), constrained_layout=True)
    surfaces = []
    for i in range(4):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        surface = ax.plot_surface(
            points[:, :, 0],
            points[:, :, 1],
            N[:, :, i],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            linewidth=0.0,
            antialiased=True,
            shade=True,
        )
        surfaces.append(surface)
        draw_shape_surface_edges(ax, geom, i)
        nodes = node_coordinates(geom)
        node_values = np.zeros(4)
        node_values[i] = 1.0
        ax.scatter(
            nodes[:, 0],
            nodes[:, 1],
            node_values,
            s=24,
            color="white",
            edgecolor="#111827",
            linewidth=0.8,
            depthshade=False,
        )
        ax.set_title(fr"$N_{i + 1}$")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.set_zlabel(fr"$N_{i + 1}$")
        ax.set_zlim(0.0, 1.05)
        ax.set_box_aspect((1.0, 1.0, 0.55))
        ax.view_init(elev=28, azim=-58)
        ax.tick_params(labelsize=8, pad=0)

    fig.colorbar(surfaces[-1], ax=fig.axes, shrink=0.72, label="shape-function value")
    fig.suptitle("Three-dimensional surface view of the 2D annular sector shape functions")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"saved: {out_path}")


def node_coordinates(geom: AnnularSectorGeometry) -> np.ndarray:
    rho = np.array([0.0, 1.0, 1.0, 0.0])
    eta = np.array([0.0, 0.0, 1.0, 1.0])
    return annular_sector_physical_coordinates(rho, eta, geom)


def draw_boundary(ax, geom: AnnularSectorGeometry, **kwargs) -> None:
    theta = np.linspace(geom.theta_start, geom.theta_end, 160)
    inner = np.column_stack(
        [
            geom.inner_radius * np.cos(theta),
            geom.inner_radius * np.sin(theta),
        ]
    )
    outer = np.column_stack(
        [
            geom.outer_radius * np.cos(theta),
            geom.outer_radius * np.sin(theta),
        ]
    )
    start = np.array(
        [
            [geom.inner_radius * np.cos(geom.theta_start), geom.inner_radius * np.sin(geom.theta_start)],
            [geom.outer_radius * np.cos(geom.theta_start), geom.outer_radius * np.sin(geom.theta_start)],
        ]
    )
    end = np.array(
        [
            [geom.inner_radius * np.cos(geom.theta_end), geom.inner_radius * np.sin(geom.theta_end)],
            [geom.outer_radius * np.cos(geom.theta_end), geom.outer_radius * np.sin(geom.theta_end)],
        ]
    )
    ax.plot(inner[:, 0], inner[:, 1], **kwargs)
    ax.plot(outer[:, 0], outer[:, 1], **kwargs)
    ax.plot(start[:, 0], start[:, 1], **kwargs)
    ax.plot(end[:, 0], end[:, 1], **kwargs)


def draw_shape_surface_edges(ax, geom: AnnularSectorGeometry, shape_index: int) -> None:
    edge = np.linspace(0.0, 1.0, 100)
    edge_sets = [
        (np.zeros_like(edge), edge),
        (np.ones_like(edge), edge),
        (edge, np.zeros_like(edge)),
        (edge, np.ones_like(edge)),
    ]
    for r_edge, s_edge in edge_sets:
        points = annular_sector_physical_coordinates(r_edge, s_edge, geom)
        values = annular_sector_shape_functions(r_edge, s_edge)[:, shape_index]
        ax.plot(points[:, 0], points[:, 1], values, color="#111827", linewidth=1.0)


if __name__ == "__main__":
    main()
