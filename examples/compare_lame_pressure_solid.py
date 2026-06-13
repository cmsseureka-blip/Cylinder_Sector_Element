from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    SolidMaterial,
    annular_sector_solid_mesh,
    assemble_stiffness,
    h8_annular_sector_solid_mesh,
    inner_cylindrical_pressure_load,
    lame_plane_strain_displacement,
    solve_dirichlet,
)


def main() -> None:
    params = dict(
        inner_radius=0.5,
        outer_radius=1.0,
        height=0.25,
        radial_divisions=8,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    pressure = 5.0e6
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    angular_cases = [1, 2, 4, 8]

    rows = []
    for angular_divisions in angular_cases:
        curved = annular_sector_solid_mesh(**params, angular_divisions=angular_divisions)
        h8 = h8_annular_sector_solid_mesh(**params, angular_divisions=angular_divisions)
        curved_metrics = solve_lame_case(curved, material, pressure, params)
        h8_metrics = solve_lame_case(h8, material, pressure, params)
        rows.append(
            {
                "angular": angular_divisions,
                "curved_error": curved_metrics["relative_rms_error"],
                "h8_error": h8_metrics["relative_rms_error"],
                "curved_outer": curved_metrics["outer_mean_error"],
                "h8_outer": h8_metrics["outer_mean_error"],
                "curved_max_u": curved_metrics["max_radial_displacement"],
                "h8_max_u": h8_metrics["max_radial_displacement"],
            }
        )

    print_table(rows)
    save_plot(rows)


def solve_lame_case(mesh, material: SolidMaterial, pressure: float, params: dict) -> dict[str, float]:
    K = assemble_stiffness(mesh, material.D)
    loads = inner_cylindrical_pressure_load(mesh, pressure)
    prescribed = plane_strain_quarter_constraints(mesh)
    result = solve_dirichlet(K, loads, prescribed)
    uvw = result.displacement.reshape((-1, 3))

    xy = mesh.nodes[:, :2]
    radii = np.linalg.norm(xy, axis=1)
    radial_dirs = xy / radii[:, None]
    numerical_u = np.sum(uvw[:, :2] * radial_dirs, axis=1)
    exact_u = lame_plane_strain_displacement(
        radii,
        params["inner_radius"],
        params["outer_radius"],
        pressure,
        material.young_modulus,
        material.poisson_ratio,
    )
    error = numerical_u - exact_u
    relative_rms_error = np.sqrt(np.mean(error * error)) / np.max(np.abs(exact_u))

    outer_mask = np.isclose(radii, params["outer_radius"])
    outer_mean_error = np.mean(np.abs(error[outer_mask])) / np.mean(np.abs(exact_u[outer_mask]))
    return {
        "relative_rms_error": float(relative_rms_error),
        "outer_mean_error": float(outer_mean_error),
        "max_radial_displacement": float(np.max(numerical_u)),
    }


def plane_strain_quarter_constraints(mesh) -> dict[int, float]:
    prescribed: dict[int, float] = {}
    for node_id in range(len(mesh.nodes)):
        prescribed[3 * node_id + 2] = 0.0

    for node_id in mesh.node_sets["theta_start"]:
        prescribed[3 * int(node_id) + 1] = 0.0
    for node_id in mesh.node_sets["theta_end"]:
        prescribed[3 * int(node_id)] = 0.0
    return prescribed


def print_table(rows: list[dict[str, float]]) -> None:
    print("Lame pressure benchmark, quarter thick cylinder, plane strain")
    print("ang div  RMS disp err curved/H8   outer disp err curved/H8   max ur curved/H8 [m]")
    for row in rows:
        print(
            f"{row['angular']:>7d}  "
            f"{row['curved_error']:>10.3e} / {row['h8_error']:>10.3e}   "
            f"{row['curved_outer']:>10.3e} / {row['h8_outer']:>10.3e}   "
            f"{row['curved_max_u']:>10.3e} / {row['h8_max_u']:>10.3e}"
        )


def save_plot(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "compare_lame_pressure_solid.png"

    x = np.array([row["angular"] for row in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    ax.plot(x, [row["curved_error"] for row in rows], marker="o", label="curved sector")
    ax.plot(x, [row["h8_error"] for row in rows], marker="s", label="H8")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(x, [str(int(v)) for v in x])
    ax.set_xlabel("angular divisions over 90 deg")
    ax.set_ylabel("relative RMS radial displacement error")
    ax.set_title("Lame pressure benchmark")
    ax.legend()
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    fig.savefig(out_path, dpi=180)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
