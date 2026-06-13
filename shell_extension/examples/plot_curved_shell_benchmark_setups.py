from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "output" / "shell_extension" / "curved_shell_benchmark_setups"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_pinched_cylinder_setup(OUT_DIR / "pinched_cylinder_setup.png")
    plot_hemisphere_setup(OUT_DIR / "hemisphere_setup.png")
    write_benchmark_notes(OUT_DIR / "curved_shell_benchmark_targets.md")
    print("curved shell benchmark setup figures")
    print(OUT_DIR)


def plot_pinched_cylinder_setup(path: Path) -> None:
    radius = 1.0
    length = 2.7
    theta = np.linspace(0.0, 2.0 * np.pi, 96)
    x = np.linspace(-length / 2.0, length / 2.0, 48)
    theta_grid, x_grid = np.meshgrid(theta, x)
    y_grid = radius * np.cos(theta_grid)
    z_grid = radius * np.sin(theta_grid)

    fig = plt.figure(figsize=(8.0, 4.9))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        color="#d8dee9",
        alpha=0.28,
        linewidth=0,
        shade=False,
    )
    ax.plot_wireframe(
        x_grid,
        y_grid,
        z_grid,
        rstride=6,
        cstride=8,
        color="#64748b",
        linewidth=0.45,
        alpha=0.68,
    )

    for end_x, label in [(-length / 2.0, "rigid diaphragm"), (length / 2.0, "rigid diaphragm")]:
        ax.plot(
            np.full_like(theta, end_x),
            radius * np.cos(theta),
            radius * np.sin(theta),
            color="#0f766e",
            linewidth=2.0,
        )
        ax.text(end_x, -1.32, 0.88, label, color="#0f766e", fontsize=8, ha="center")

    load_points = [
        (0.0, radius, 0.0, 0.0, -0.70, 0.0),
        (0.0, -radius, 0.0, 0.0, 0.70, 0.0),
    ]
    for px, py, pz, ux, uy, uz in load_points:
        ax.quiver(
            px,
            py,
            pz,
            ux,
            uy,
            uz,
            color="#b91c1c",
            arrow_length_ratio=0.22,
            linewidth=2.4,
        )
    ax.text(0.0, 1.34, 0.16, "P", color="#b91c1c", fontsize=11, ha="center")
    ax.text(0.0, -1.34, -0.16, "P", color="#b91c1c", fontsize=11, ha="center")
    ax.text(0.0, 0.0, 1.30, "measure radial displacement at load", color="#1f2937", fontsize=8, ha="center")

    ax.set_title("Thin pinched-cylinder curved-shell benchmark target", pad=12)
    ax.set_box_aspect((length, 2.1 * radius, 2.1 * radius))
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.45, 1.45)
    ax.set_zlim(-1.15, 1.45)
    fig.text(
        0.5,
        0.045,
        "Future curved-shell target: opposed mid-span radial point loads, rigid diaphragm ends.\n"
        "Not solved with the current flat annular element.",
        ha="center",
        fontsize=8.5,
        color="#334155",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_hemisphere_setup(path: Path) -> None:
    radius = 1.0
    cut_angle = np.deg2rad(18.0)
    phi = np.linspace(cut_angle, np.pi / 2.0, 56)
    theta = np.linspace(0.0, 2.0 * np.pi, 112)
    theta_grid, phi_grid = np.meshgrid(theta, phi)
    x_grid = radius * np.sin(phi_grid) * np.cos(theta_grid)
    y_grid = radius * np.sin(phi_grid) * np.sin(theta_grid)
    z_grid = radius * np.cos(phi_grid)

    fig = plt.figure(figsize=(7.3, 5.3))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        color="#e5e7eb",
        alpha=0.34,
        linewidth=0,
        shade=False,
    )
    ax.plot_wireframe(
        x_grid,
        y_grid,
        z_grid,
        rstride=5,
        cstride=8,
        color="#64748b",
        linewidth=0.45,
        alpha=0.66,
    )

    top_r = radius * np.sin(cut_angle)
    top_z = radius * np.cos(cut_angle)
    ax.plot(
        top_r * np.cos(theta),
        top_r * np.sin(theta),
        np.full_like(theta, top_z),
        color="#d97706",
        linewidth=2.0,
    )
    ax.plot(
        radius * np.cos(theta),
        radius * np.sin(theta),
        np.zeros_like(theta),
        color="#0f766e",
        linewidth=1.8,
    )
    ax.text(0.0, -0.43, top_z + 0.08, "18 deg top cut-out", color="#d97706", fontsize=8, ha="center")
    ax.text(0.0, -1.18, 0.02, "free equator", color="#0f766e", fontsize=8, ha="center")

    load_data = [
        (radius, 0.0, 0.0, -0.55, 0.0, 0.0, "in"),
        (-radius, 0.0, 0.0, 0.55, 0.0, 0.0, "in"),
        (0.0, radius, 0.0, 0.0, 0.55, 0.0, "out"),
        (0.0, -radius, 0.0, 0.0, -0.55, 0.0, "out"),
    ]
    for px, py, pz, ux, uy, uz, label in load_data:
        ax.quiver(
            px,
            py,
            pz,
            ux,
            uy,
            uz,
            color="#b91c1c",
            arrow_length_ratio=0.25,
            linewidth=2.3,
        )
        ax.text(px + 0.18 * np.sign(px), py + 0.18 * np.sign(py), pz - 0.08, label, color="#b91c1c", fontsize=8, ha="center")

    ax.set_title("Hemispherical shell curved-shell benchmark target", pad=12)
    ax.set_box_aspect((2.0, 2.0, 1.15))
    ax.view_init(elev=24, azim=-42)
    ax.set_axis_off()
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.28, 1.28)
    ax.set_zlim(-0.12, 1.15)
    fig.text(
        0.5,
        0.045,
        "Future curved-shell target: top opening, free edges, alternating self-equilibrating radial loads.\n"
        "Not solved with the current flat annular element.",
        ha="center",
        fontsize=8.5,
        color="#334155",
    )
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def write_benchmark_notes(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "# Curved-shell benchmark targets",
                "",
                "These figures document future curved-shell acceptance tests. They are not",
                "validation results for the present flat annular-sector shell prototype.",
                "",
                "## Thin pinched cylinder",
                "",
                "- Typical setup: cylindrical shell with rigid diaphragm ends and two opposed",
                "  radial point loads at mid-span.",
                "- Common benchmark data: L = 600, R = 300, h = 3, E = 3.0e6, nu = 0.3,",
                "  P = 1.",
                "- Common load-point displacement target: about 1.825e-5 in the usual unit",
                "  convention.",
                "- What it should test here: curved membrane-bending coupling, concentrated",
                "  load handling, and thin-shell locking behavior.",
                "",
                "## Hemispherical shell",
                "",
                "- Typical setup: spherical hemisphere with an 18 degree top cut-out, free top",
                "  and equatorial edges, and four self-equilibrating alternating radial point",
                "  loads.",
                "- Common benchmark data: R = 10, h = 0.04, E = 6.825e7, nu = 0.3, P = 1.",
                "- Common MITC16-normalized load-point displacement target: about 0.09355.",
                "- What it should test here: doubly curved geometry, inextensional bending,",
                "  free-edge behavior, and covariant assumed-strain robustness.",
                "",
                "A true curved-shell formulation should be implemented before these are solved:",
                "3D midsurface mapping, local directors, covariant membrane/bending/shear",
                "strains, curved-shell MITC tying, and boundary/load definitions in physical",
                "directions.",
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
