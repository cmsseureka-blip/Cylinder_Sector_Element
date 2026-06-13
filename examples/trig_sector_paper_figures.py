from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    annular_sector_trig_shape_functions,
    annular_sector_trig_solid_mesh,
)
from plate_element.sector import trig_angular_shape_functions  # noqa: E402


OUT_DIR = ROOT / "output" / "trig_sector_candidate"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_natural_mapping(OUT_DIR / "trig_natural_mapping.png")
    save_angular_basis(OUT_DIR / "trig_angular_basis.png")
    save_shape_function_surfaces(OUT_DIR / "trig_shape_function_surfaces.png")
    save_solid_element_3d(OUT_DIR / "trig_solid_element_3d.png")
    save_radial_refinement_plot(OUT_DIR / "trig_radial_refinement.png")


def save_natural_mapping(path: Path) -> None:
    ri, ro = 0.55, 1.0
    theta_s, theta_e = 0.0, 0.5 * np.pi
    theta_m = 0.5 * (theta_s + theta_e)
    nodes_rs = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 0.5],
            [1.0, 0.5],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )
    node_angles = np.array([theta_s, theta_s, theta_m, theta_m, theta_e, theta_e])
    node_radii = np.array([ri, ro, ri, ro, ri, ro])
    nodes_xy = np.column_stack((node_radii * np.cos(node_angles), node_radii * np.sin(node_angles)))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), constrained_layout=True)

    ax = axes[0]
    ax.set_title("natural domain")
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="0.2", linewidth=1.6)
    for s in [0.0, 0.5, 1.0]:
        ax.plot([0, 1], [s, s], color="0.72", linewidth=1.0, linestyle="--")
    for r in [0.0, 1.0]:
        ax.plot([r, r], [0, 1], color="0.72", linewidth=1.0, linestyle="--")
    ax.scatter(nodes_rs[:, 0], nodes_rs[:, 1], s=46, color="#1f77b4", zorder=3)
    for idx, (r, s) in enumerate(nodes_rs, start=1):
        ax.text(r + 0.025, s + 0.025, str(idx), fontsize=9)
    ax.annotate("", xy=(0.97, -0.08), xytext=(0.05, -0.08), arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.annotate("", xy=(-0.08, 0.97), xytext=(-0.08, 0.05), arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.text(0.5, -0.17, r"$r$", ha="center")
    ax.text(-0.16, 0.5, r"$s$", va="center", rotation=90)
    ax.set_aspect("equal")
    ax.set_xlim(-0.2, 1.15)
    ax.set_ylim(-0.22, 1.14)
    ax.axis("off")

    ax = axes[1]
    ax.set_title("physical annular sector")
    theta = np.linspace(theta_s, theta_e, 160)
    for radius, label_r in [(ri, r"$R_i$"), (ro, r"$R_o$")]:
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="0.2", linewidth=1.6)
        mid = int(len(theta) * 0.68)
        ax.text(
            radius * np.cos(theta[mid]) + 0.02,
            radius * np.sin(theta[mid]) + 0.02,
            label_r,
            fontsize=9,
        )
    for theta_i in [theta_s, theta_m, theta_e]:
        ax.plot([ri * np.cos(theta_i), ro * np.cos(theta_i)], [ri * np.sin(theta_i), ro * np.sin(theta_i)], color="0.35", linewidth=1.1)
    ax.scatter(nodes_xy[:, 0], nodes_xy[:, 1], s=46, color="#d62728", zorder=3)
    for idx, (x, y) in enumerate(nodes_xy, start=1):
        ax.text(x + 0.025, y + 0.025, str(idx), fontsize=9)
    ax.annotate(r"$\theta_s$", xy=(0.95, 0.0), xytext=(0.75, -0.15), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate(r"$\theta_s+\phi/2$", xy=(0.72, 0.72), xytext=(0.28, 0.88), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate(r"$\theta_e$", xy=(0.0, 0.95), xytext=(-0.23, 0.76), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_aspect("equal")
    ax.set_xlim(-0.28, 1.13)
    ax.set_ylim(-0.22, 1.14)
    ax.axis("off")

    fig.suptitle("Six-node trigonometric annular sector mapping")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"saved: {path}")


def save_angular_basis(path: Path) -> None:
    angle = 0.5 * np.pi
    s = np.linspace(0.0, 1.0, 400)
    psi = trig_angular_shape_functions(s, angle)
    theta = angle * s
    theta_nodes = np.array([0.0, 0.5 * angle, angle])
    psi_nodes = trig_angular_shape_functions(np.array([0.0, 0.5, 1.0]), angle)
    cos_repro = psi @ np.cos(theta_nodes)
    sin_repro = psi @ np.sin(theta_nodes)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    ax = axes[0]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for i, color in enumerate(colors):
        ax.plot(s, psi[:, i], linewidth=2.2, color=color, label=rf"$\Psi_{i + 1}$")
        ax.scatter([0.0, 0.5, 1.0], psi_nodes[:, i], color=color, s=32, zorder=3)
    ax.axhline(0.0, color="0.2", linewidth=0.8)
    ax.set_xlabel(r"natural angular coordinate $s$")
    ax.set_ylabel(r"$\Psi_b(s)$")
    ax.set_title("trigonometric angular basis")
    ax.grid(True, linewidth=0.4, alpha=0.35)
    ax.legend(frameon=False, loc="best")

    ax = axes[1]
    ax.plot(s, np.cos(theta), color="#1f77b4", linewidth=2.2, label=r"$\cos\theta(s)$ exact")
    ax.plot(s, cos_repro, color="#1f77b4", linewidth=1.4, linestyle="--", label=r"$\sum_b\Psi_b\cos\theta_b$")
    ax.plot(s, np.sin(theta), color="#d62728", linewidth=2.2, label=r"$\sin\theta(s)$ exact")
    ax.plot(s, sin_repro, color="#d62728", linewidth=1.4, linestyle="--", label=r"$\sum_b\Psi_b\sin\theta_b$")
    ax.set_xlabel(r"natural angular coordinate $s$")
    ax.set_ylabel("coordinate function")
    ax.set_title("exact circular-coordinate reproduction")
    ax.grid(True, linewidth=0.4, alpha=0.35)
    ax.legend(frameon=False, fontsize=8)

    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"saved: {path}")


def save_shape_function_surfaces(path: Path) -> None:
    ri, ro = 0.55, 1.0
    angle = 0.5 * np.pi
    r = np.linspace(0.0, 1.0, 80)
    s = np.linspace(0.0, 1.0, 120)
    Rn, Sn = np.meshgrid(r, s, indexing="ij")
    N = annular_sector_trig_shape_functions(Rn, Sn, angle)
    radius = ri + (ro - ri) * Rn
    theta = angle * Sn
    X = radius * np.cos(theta)
    Y = radius * np.sin(theta)

    fig, axes = plt.subplots(2, 3, figsize=(11.3, 7.2), constrained_layout=True)
    levels = np.linspace(-0.15, 1.0, 24)
    for i, ax in enumerate(axes.flat):
        contour = ax.contourf(X, Y, N[..., i], levels=levels, cmap="viridis", extend="both")
        ax.contour(X, Y, N[..., i], levels=[0.0, 0.25, 0.5, 0.75, 1.0], colors="white", linewidths=0.45, alpha=0.7)
        draw_annular_grid(ax, ri, ro, 0.0, angle, color="0.15", linewidth=0.7)
        ax.set_aspect("equal")
        ax.set_title(rf"$N_{i + 1}$")
        ax.axis("off")
    fig.colorbar(contour, ax=axes.ravel().tolist(), shrink=0.82, label="shape-function value")
    fig.suptitle("Six-node trigonometric annular sector shape functions")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"saved: {path}")


def save_solid_element_3d(path: Path) -> None:
    mesh = annular_sector_trig_solid_mesh(
        inner_radius=0.55,
        outer_radius=1.0,
        height=0.75,
        radial_divisions=1,
        angular_divisions=1,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    nodes = mesh.nodes
    conn = mesh.elements[0]
    xyz = nodes[np.asarray(conn, dtype=int)]

    natural = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [1.0, 0.5, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.5, 1.0],
            [1.0, 0.5, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    edges = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (8, 9),
        (10, 11),
        (0, 2),
        (2, 4),
        (1, 3),
        (3, 5),
        (6, 8),
        (8, 10),
        (7, 9),
        (9, 11),
        (0, 6),
        (1, 7),
        (2, 8),
        (3, 9),
        (4, 10),
        (5, 11),
    ]

    fig = plt.figure(figsize=(12.2, 6.2), constrained_layout=True)
    ax_nat = fig.add_subplot(121, projection="3d")
    ax_phys = fig.add_subplot(122, projection="3d")

    natural_faces = [
        [natural[i] for i in [0, 1, 3, 2]],
        [natural[i] for i in [2, 3, 5, 4]],
        [natural[i] for i in [6, 7, 9, 8]],
        [natural[i] for i in [8, 9, 11, 10]],
        [natural[i] for i in [0, 2, 8, 6]],
        [natural[i] for i in [1, 3, 9, 7]],
        [natural[i] for i in [2, 4, 10, 8]],
        [natural[i] for i in [3, 5, 11, 9]],
    ]
    ax_nat.add_collection3d(
        Poly3DCollection(natural_faces, facecolor="#d9e8fb", alpha=0.18, edgecolor="none")
    )
    draw_3d_edges(ax_nat, natural, edges, color="0.15", linewidth=1.25)
    ax_nat.scatter(natural[:, 0], natural[:, 1], natural[:, 2], color="#1f77b4", s=30, depthshade=False)
    for i, point in enumerate(natural, start=1):
        ax_nat.text(point[0] + 0.03, point[1] + 0.03, point[2] + 0.03, str(i), fontsize=8)
    ax_nat.text(0.10, 0.04, -0.18, r"$N_A=L_a(r)\Psi_b(s)M_c(t)$", fontsize=10)
    ax_nat.set_title("natural tensor-product layout")
    ax_nat.set_xlabel("$r$")
    ax_nat.set_ylabel("$s$")
    ax_nat.set_zlabel("$t$")
    ax_nat.set_box_aspect((1.0, 1.0, 1.0))
    ax_nat.view_init(elev=24, azim=-55)

    # Curved surfaces are rendered from parametric grids for clarity.
    ri, ro, height, angle = 0.55, 1.0, 0.75, 0.5 * np.pi
    theta = np.linspace(0.0, angle, 60)
    z = np.linspace(0.0, height, 10)
    T, Z = np.meshgrid(theta, z)
    for radius, color, alpha in [(ri, "#9ecae1", 0.38), (ro, "#c6dbef", 0.20)]:
        X = radius * np.cos(T)
        Y = radius * np.sin(T)
        ax_phys.plot_surface(X, Y, Z, color=color, alpha=alpha, edgecolor="none", shade=False)
    for theta_i, color in [(0.0, "#fdd0a2"), (angle, "#fdd0a2")]:
        rr = np.linspace(ri, ro, 12)
        R, Z2 = np.meshgrid(rr, z)
        ax_phys.plot_surface(
            R * np.cos(theta_i),
            R * np.sin(theta_i),
            Z2,
            color=color,
            alpha=0.25,
            edgecolor="none",
            shade=False,
        )

    draw_3d_edges(ax_phys, xyz, edges, color="0.12", linewidth=1.35)
    ax_phys.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="#08306b", s=34, depthshade=False)
    for i, point in enumerate(xyz, start=1):
        ax_phys.text(point[0], point[1], point[2] + 0.025, str(i), fontsize=8)

    ax_phys.text(0.76, 0.10, -0.10, "$r$", fontsize=11)
    ax_phys.text(0.20, 0.72, -0.10, "$s$", fontsize=11)
    ax_phys.text(0.25, -0.06, 0.60, "$t$", fontsize=11)
    ax_phys.set_title("physical annular sector solid")
    ax_phys.set_xlabel("$x$")
    ax_phys.set_ylabel("$y$")
    ax_phys.set_zlabel("$z$")
    ax_phys.view_init(elev=24, azim=-54)
    set_axes_equal(ax_phys)
    fig.suptitle("Twelve-node solid extension of the six-node sector shape functions")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


def save_radial_refinement_plot(path: Path) -> None:
    csv_path = OUT_DIR / "lame_candidate_comparison.csv"
    radial_table = OUT_DIR / "trig_radial_spot_table.tex"
    radial_rows = read_radial_rows_from_tex(radial_table)

    fig, ax = plt.subplots(figsize=(6.6, 4.6), constrained_layout=True)
    x = [row["radial"] for row in radial_rows]
    ax.plot(x, [row["eu"] for row in radial_rows], marker="o", linewidth=2.0, label=r"$e_u$")
    ax.plot(x, [row["etheta"] for row in radial_rows], marker="s", linewidth=2.0, label=r"$e_\theta$")
    ax.plot(x, [row["evm"] for row in radial_rows], marker="D", linewidth=2.0, label=r"$e_{vm}$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("radial divisions")
    ax.set_ylabel("relative RMS error")
    ax.set_title("Trig12 radial refinement with one circumferential sector")
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"saved: {path}")


def read_radial_rows_from_tex(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "&" not in line or "\\times" not in line:
            continue
        parts = [part.strip().replace("\\\\", "") for part in line.split("&")]
        if len(parts) < 5:
            continue
        rows.append(
            {
                "radial": float(parts[0]),
                "eu": parse_latex_scientific(parts[2]),
                "etheta": parse_latex_scientific(parts[3]),
                "evm": parse_latex_scientific(parts[4]),
            }
        )
    return rows


def parse_latex_scientific(value: str) -> float:
    cleaned = value.replace("$", "").replace("{", "").replace("}", "")
    mantissa, exponent = cleaned.split("\\times10^")
    return float(mantissa) * 10.0 ** float(exponent)


def draw_annular_grid(ax, ri: float, ro: float, theta_s: float, theta_e: float, **kwargs) -> None:
    theta = np.linspace(theta_s, theta_e, 120)
    for radius in [ri, ro]:
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), **kwargs)
    for theta_i in [theta_s, 0.5 * (theta_s + theta_e), theta_e]:
        ax.plot([ri * np.cos(theta_i), ro * np.cos(theta_i)], [ri * np.sin(theta_i), ro * np.sin(theta_i)], **kwargs)


def draw_3d_edges(ax, points: np.ndarray, edges: list[tuple[int, int]], **kwargs) -> None:
    segments = [[points[i], points[j]] for i, j in edges]
    ax.add_collection3d(Line3DCollection(segments, **kwargs))


def set_axes_equal(ax) -> None:
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    centers = np.mean(limits, axis=1)
    radius = 0.5 * np.max(limits[:, 1] - limits[:, 0])
    ax.set_xlim3d([centers[0] - radius, centers[0] + radius])
    ax.set_ylim3d([centers[1] - radius, centers[1] + radius])
    ax.set_zlim3d([centers[2] - radius, centers[2] + radius])


if __name__ == "__main__":
    main()
