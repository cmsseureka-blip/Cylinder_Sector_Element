from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Wedge
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import annular_sector_solid_shape_functions  # noqa: E402


OUT = ROOT / "output"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    save_element_mapping()
    save_shape_function_panel()
    save_lame_benchmark_setup()


def save_element_mapping() -> None:
    fig = plt.figure(figsize=(11.0, 4.8), constrained_layout=True)
    ax_nat = fig.add_subplot(1, 2, 1, projection="3d")
    ax_phys = fig.add_subplot(1, 2, 2, projection="3d")

    natural_nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    draw_unit_cube_faces(ax_nat, natural_nodes)
    draw_unit_cube_grid(ax_nat)
    draw_edges(ax_nat, natural_nodes, edges, color="#1e293b", linewidth=2.0)
    ax_nat.scatter(
        natural_nodes[:, 0],
        natural_nodes[:, 1],
        natural_nodes[:, 2],
        s=44,
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.8,
        depthshade=False,
    )
    for i, point in enumerate(natural_nodes, start=1):
        ax_nat.text(*(point + np.array([0.03, 0.03, 0.03])), str(i), fontsize=10, weight="bold")
    ax_nat.set_xlabel(r"$r$")
    ax_nat.set_ylabel(r"$s$")
    ax_nat.set_zlabel(r"$t$")
    ax_nat.set_title("(a) Natural coordinate element")
    ax_nat.text2D(0.28, 0.92, r"$0\leq r,s,t\leq1$", transform=ax_nat.transAxes, fontsize=10)
    ax_nat.set_xticks([0.0, 0.5, 1.0])
    ax_nat.set_yticks([0.0, 0.5, 1.0])
    ax_nat.set_zticks([0.0, 0.5, 1.0])
    ax_nat.tick_params(labelsize=8, pad=0)
    ax_nat.set_box_aspect((1, 1, 0.75))
    ax_nat.view_init(elev=22, azim=-55)

    ri, ro = 0.65, 1.35
    theta_s, theta_e = np.deg2rad(18.0), np.deg2rad(82.0)
    zb, zt = 0.0, 0.8
    phys_nodes = physical_nodes(ri, ro, theta_s, theta_e, zb, zt)
    draw_sector_surfaces(ax_phys, ri, ro, theta_s, theta_e, zb, zt)
    draw_sector_edges(ax_phys, ri, ro, theta_s, theta_e, zb, zt)
    ax_phys.scatter(phys_nodes[:, 0], phys_nodes[:, 1], phys_nodes[:, 2], s=38, color="#d62728")
    for i, point in enumerate(phys_nodes, start=1):
        ax_phys.text(point[0], point[1], point[2] + 0.045, str(i), fontsize=10, weight="bold")
    ax_phys.quiver(0, 0, 0, 0.55, 0, 0, color="#4a5568", arrow_length_ratio=0.16)
    ax_phys.quiver(0, 0, 0, 0, 0.55, 0, color="#4a5568", arrow_length_ratio=0.16)
    ax_phys.quiver(0, 0, 0, 0, 0, 0.55, color="#4a5568", arrow_length_ratio=0.16)
    ax_phys.text(0.62, 0, 0, "$x$", color="#4a5568")
    ax_phys.text(0, 0.62, 0, "$y$", color="#4a5568")
    ax_phys.text(0, 0, 0.62, "$z$", color="#4a5568")
    ax_phys.set_title("(b) Cylindrical-coordinate mapping")
    ax_phys.set_axis_off()
    ax_phys.set_box_aspect((1.2, 1.2, 0.7))
    ax_phys.view_init(elev=25, azim=-62)

    fig.suptitle("Eight-node cylindrical-coordinate solid sector element", fontsize=14)
    out = OUT / "proposed_element_mapping.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"saved: {out}")


def save_shape_function_panel() -> None:
    ri, ro = 0.55, 1.0
    theta_s, theta_e = 0.0, 0.5 * np.pi
    rho = np.linspace(0.0, 1.0, 90)
    eta = np.linspace(0.0, 1.0, 90)
    Rho, Eta = np.meshgrid(rho, eta, indexing="ij")
    radius = ri + (ro - ri) * Rho
    theta = theta_s + (theta_e - theta_s) * Eta
    X = radius * np.cos(theta)
    Y = radius * np.sin(theta)

    fig, axes = plt.subplots(2, 4, figsize=(12.0, 5.7), constrained_layout=True)
    plotted = None
    for local_index in range(8):
        row = 0 if local_index < 4 else 1
        col = local_index % 4
        ax = axes[row, col]
        zeta = 0.0 if row == 0 else 1.0
        values = annular_sector_solid_shape_functions(Rho, Eta, zeta)[..., local_index]
        plotted = ax.pcolormesh(X, Y, values, shading="gouraud", cmap="viridis", vmin=0.0, vmax=1.0)
        draw_sector_boundary_2d(ax, ri, ro, theta_s, theta_e)
        nx, ny = shape_node_xy(local_index + 1, ri, ro, theta_s, theta_e)
        ax.scatter([nx], [ny], s=26, color="white", edgecolor="black", linewidth=0.8, zorder=5)
        ax.set_aspect("equal")
        ax.set_axis_off()
        face = r"$t=0$" if row == 0 else r"$t=1$"
        ax.set_title(rf"$N_{local_index + 1}$ on {face}", fontsize=10)

    if plotted is not None:
        fig.colorbar(plotted, ax=axes.ravel().tolist(), shrink=0.82, label="shape function value")
    fig.suptitle("Shape functions on the bottom and top annular sector faces", fontsize=14)
    out = OUT / "sector_solid_shape_functions.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"saved: {out}")


def save_lame_benchmark_setup() -> None:
    fig = plt.figure(figsize=(11.0, 4.7), constrained_layout=True)
    ax2d = fig.add_subplot(1, 2, 1)
    ax3d = fig.add_subplot(1, 2, 2, projection="3d")

    ri, ro, h = 0.55, 1.0, 0.32
    theta_s, theta_e = 0.0, 0.5 * np.pi

    wedge = Wedge((0, 0), ro, 0, 90, width=ro - ri, facecolor="#dbeafe", edgecolor="#1f2937", linewidth=1.4)
    ax2d.add_patch(wedge)
    draw_pressure_arrows_2d(ax2d, ri, theta_s, theta_e)
    ax2d.plot([ri, ro], [0, 0], color="#111827", linewidth=1.4)
    ax2d.plot([0, 0], [ri, ro], color="#111827", linewidth=1.4)
    ax2d.text(0.78, -0.08, r"$u_y=0$", ha="center", va="top", fontsize=11)
    ax2d.text(-0.08, 0.78, r"$u_x=0$", ha="right", va="center", rotation=90, fontsize=11)
    ax2d.text(0.34, 0.22, r"$p_i$", color="#dc2626", fontsize=12, weight="bold")
    ax2d.annotate(r"$R_i$", xy=(ri, 0.0), xytext=(0.34, -0.18), arrowprops=dict(arrowstyle="<->", linewidth=0.9), ha="center")
    ax2d.annotate(r"$R_o$", xy=(ro / np.sqrt(2), ro / np.sqrt(2)), xytext=(0.58, 0.86), arrowprops=dict(arrowstyle="<->", linewidth=0.9), ha="center")
    ax2d.set_xlim(-0.18, 1.15)
    ax2d.set_ylim(-0.22, 1.15)
    ax2d.set_aspect("equal")
    ax2d.set_axis_off()
    ax2d.set_title("(a) Quarter-cylinder symmetry model")

    draw_sector_surfaces(ax3d, ri, ro, theta_s, theta_e, 0.0, h, alpha=0.18)
    draw_sector_edges(ax3d, ri, ro, theta_s, theta_e, 0.0, h)
    draw_pressure_arrows_3d(ax3d, ri, h, theta_s, theta_e)
    ax3d.text(0.0, 0.0, h + 0.08, r"$u_z=0$ plane strain", fontsize=10)
    ax3d.set_axis_off()
    ax3d.set_box_aspect((1.2, 1.2, 0.45))
    ax3d.view_init(elev=25, azim=-55)
    ax3d.set_title("(b) Internal pressure on the exact cylindrical face")

    fig.suptitle("Lame thick cylinder benchmark setup", fontsize=14)
    out = OUT / "lame_benchmark_setup.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"saved: {out}")


def draw_edges(ax, nodes: np.ndarray, edges: list[tuple[int, int]], **kwargs) -> None:
    for i, j in edges:
        segment = nodes[[i, j]]
        ax.plot(segment[:, 0], segment[:, 1], segment[:, 2], **kwargs)


def draw_unit_cube_faces(ax, nodes: np.ndarray) -> None:
    faces = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    collection = Poly3DCollection(
        [[nodes[index] for index in face] for face in faces],
        facecolors="#dbeafe",
        edgecolors="none",
        alpha=0.22,
    )
    ax.add_collection3d(collection)


def draw_unit_cube_grid(ax) -> None:
    values = (0.25, 0.5, 0.75)
    for value in values:
        ax.plot([value, value], [0.0, 1.0], [0.0, 0.0], color="#94a3b8", linewidth=0.6, linestyle="--")
        ax.plot([0.0, 1.0], [value, value], [0.0, 0.0], color="#94a3b8", linewidth=0.6, linestyle="--")
        ax.plot([value, value], [0.0, 1.0], [1.0, 1.0], color="#94a3b8", linewidth=0.6, linestyle="--")
        ax.plot([0.0, 1.0], [value, value], [1.0, 1.0], color="#94a3b8", linewidth=0.6, linestyle="--")
        ax.plot([0.0, 0.0], [value, value], [0.0, 1.0], color="#94a3b8", linewidth=0.6, linestyle="--")
        ax.plot([1.0, 1.0], [value, value], [0.0, 1.0], color="#94a3b8", linewidth=0.6, linestyle="--")


def physical_nodes(ri: float, ro: float, ts: float, te: float, zb: float, zt: float) -> np.ndarray:
    data = [
        (ri, ts, zb),
        (ro, ts, zb),
        (ro, te, zb),
        (ri, te, zb),
        (ri, ts, zt),
        (ro, ts, zt),
        (ro, te, zt),
        (ri, te, zt),
    ]
    return np.array([[r * np.cos(t), r * np.sin(t), z] for r, t, z in data], dtype=float)


def draw_sector_surfaces(
    ax,
    ri: float,
    ro: float,
    ts: float,
    te: float,
    zb: float,
    zt: float,
    alpha: float = 0.16,
) -> None:
    theta = np.linspace(ts, te, 32)
    z = np.linspace(zb, zt, 8)
    T, Z = np.meshgrid(theta, z)
    for radius, color in ((ri, "#93c5fd"), (ro, "#bfdbfe")):
        X = radius * np.cos(T)
        Y = radius * np.sin(T)
        ax.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0, shade=False)

    rr = np.linspace(ri, ro, 8)
    tt = np.linspace(ts, te, 32)
    R, T2 = np.meshgrid(rr, tt)
    for zval in (zb, zt):
        X = R * np.cos(T2)
        Y = R * np.sin(T2)
        Z = np.full_like(X, zval)
        ax.plot_surface(X, Y, Z, color="#dbeafe", alpha=alpha, linewidth=0, shade=False)


def draw_sector_edges(ax, ri: float, ro: float, ts: float, te: float, zb: float, zt: float) -> None:
    theta = np.linspace(ts, te, 80)
    for z in (zb, zt):
        for radius in (ri, ro):
            ax.plot(radius * np.cos(theta), radius * np.sin(theta), np.full_like(theta, z), color="#1f2937", linewidth=1.5)
        for angle in (ts, te):
            ax.plot([ri * np.cos(angle), ro * np.cos(angle)], [ri * np.sin(angle), ro * np.sin(angle)], [z, z], color="#1f2937", linewidth=1.5)
    for radius in (ri, ro):
        for angle in (ts, te):
            ax.plot(
                [radius * np.cos(angle), radius * np.cos(angle)],
                [radius * np.sin(angle), radius * np.sin(angle)],
                [zb, zt],
                color="#1f2937",
                linewidth=1.5,
            )


def draw_sector_boundary_2d(ax, ri: float, ro: float, ts: float, te: float) -> None:
    theta = np.linspace(ts, te, 100)
    ax.plot(ri * np.cos(theta), ri * np.sin(theta), color="black", linewidth=0.9)
    ax.plot(ro * np.cos(theta), ro * np.sin(theta), color="black", linewidth=0.9)
    for angle in (ts, te):
        ax.plot([ri * np.cos(angle), ro * np.cos(angle)], [ri * np.sin(angle), ro * np.sin(angle)], color="black", linewidth=0.9)


def shape_node_xy(node: int, ri: float, ro: float, ts: float, te: float) -> tuple[float, float]:
    lookup = {
        1: (ri, ts),
        2: (ro, ts),
        3: (ro, te),
        4: (ri, te),
        5: (ri, ts),
        6: (ro, ts),
        7: (ro, te),
        8: (ri, te),
    }
    radius, theta = lookup[node]
    return radius * np.cos(theta), radius * np.sin(theta)


def draw_pressure_arrows_2d(ax, ri: float, ts: float, te: float) -> None:
    for theta in np.linspace(ts + 0.12, te - 0.12, 7):
        start = np.array([ri * np.cos(theta), ri * np.sin(theta)])
        vec = 0.15 * np.array([np.cos(theta), np.sin(theta)])
        ax.arrow(
            start[0],
            start[1],
            vec[0],
            vec[1],
            width=0.006,
            head_width=0.035,
            head_length=0.045,
            color="#dc2626",
            length_includes_head=True,
        )


def draw_pressure_arrows_3d(ax, ri: float, height: float, ts: float, te: float) -> None:
    for theta in np.linspace(ts + 0.18, te - 0.18, 5):
        for z in (0.12 * height, 0.65 * height):
            x = ri * np.cos(theta)
            y = ri * np.sin(theta)
            ax.quiver(
                x,
                y,
                z,
                0.16 * np.cos(theta),
                0.16 * np.sin(theta),
                0.0,
                color="#dc2626",
                arrow_length_ratio=0.25,
                linewidth=1.2,
            )


if __name__ == "__main__":
    main()
