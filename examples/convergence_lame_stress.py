from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from compare_lame_pressure_solid import plane_strain_quarter_constraints  # noqa: E402
from plate_element import (  # noqa: E402
    SolidMaterial,
    annular_sector_solid_mesh,
    assemble_stiffness,
    element_results,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
    inner_cylindrical_pressure_load,
    lame_plane_strain_stress,
    solve_dirichlet,
    von_mises_3d,
)


def main() -> None:
    params = dict(
        inner_radius=0.5,
        outer_radius=1.0,
        height=0.25,
        radial_divisions=12,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    angular_cases = [1, 2, 4, 8, 16]
    pressure = 5.0e6
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    rows = []
    for angular_divisions in angular_cases:
        for element_name, factory in (
            ("curved_sector", annular_sector_solid_mesh),
            ("H8", h8_annular_sector_solid_mesh),
            ("H20", h20_annular_sector_solid_mesh),
        ):
            mesh = factory(**params, angular_divisions=angular_divisions)
            metrics = solve_stress_case(mesh, material, pressure, params)
            rows.append(
                {
                    "element": element_name,
                    "radial_divisions": params["radial_divisions"],
                    "angular_divisions": angular_divisions,
                    "axial_divisions": params["axial_divisions"],
                    "nodes": len(mesh.nodes),
                    "elements": len(mesh.elements),
                    "dof": mesh.dofs_per_node * len(mesh.nodes),
                    **metrics,
                }
            )

    write_csv(rows)
    print_table(rows)
    save_plot(rows)


def solve_stress_case(
    mesh,
    material: SolidMaterial,
    pressure: float,
    params: dict,
) -> dict[str, float]:
    K = assemble_stiffness(mesh, material.D)
    loads = inner_cylindrical_pressure_load(mesh, pressure)
    result = solve_dirichlet(K, loads, plane_strain_quarter_constraints(mesh))
    values = element_results(mesh, result.displacement, material.D)

    centers = mesh.nodes[mesh.elements].mean(axis=1)
    radii = np.linalg.norm(centers[:, :2], axis=1)
    theta = np.arctan2(centers[:, 1], centers[:, 0])
    cylindrical = cartesian_to_cylindrical_stress(values["stress"], theta)
    exact = lame_plane_strain_stress(
        radii,
        params["inner_radius"],
        params["outer_radius"],
        pressure,
        material.poisson_ratio,
    )

    exact_cartesian = cylindrical_to_cartesian_stress(exact, theta)
    exact_vm = von_mises_3d(exact_cartesian)
    numerical_vm = values["von_mises"]

    return {
        "sigma_r_error": relative_rms(cylindrical[:, 0] - exact[:, 0], exact[:, 0]),
        "sigma_theta_error": relative_rms(cylindrical[:, 1] - exact[:, 1], exact[:, 1]),
        "sigma_z_error": relative_rms(cylindrical[:, 2] - exact[:, 2], exact[:, 2]),
        "von_mises_error": relative_rms(numerical_vm - exact_vm, exact_vm),
    }


def cartesian_to_cylindrical_stress(stress: np.ndarray, theta: np.ndarray) -> np.ndarray:
    sx = stress[:, 0]
    sy = stress[:, 1]
    sz = stress[:, 2]
    txy = stress[:, 3]
    c = np.cos(theta)
    s = np.sin(theta)
    sigma_r = c * c * sx + s * s * sy + 2.0 * c * s * txy
    sigma_theta = s * s * sx + c * c * sy - 2.0 * c * s * txy
    sigma_rtheta = -c * s * sx + c * s * sy + (c * c - s * s) * txy
    return np.stack([sigma_r, sigma_theta, sz, sigma_rtheta], axis=-1)


def cylindrical_to_cartesian_stress(cylindrical: np.ndarray, theta: np.ndarray) -> np.ndarray:
    sr = cylindrical[:, 0]
    st = cylindrical[:, 1]
    sz = cylindrical[:, 2]
    c = np.cos(theta)
    s = np.sin(theta)
    sx = c * c * sr + s * s * st
    sy = s * s * sr + c * c * st
    txy = c * s * (sr - st)
    return np.stack([sx, sy, sz, txy, np.zeros_like(sz), np.zeros_like(sz)], axis=-1)


def relative_rms(error: np.ndarray, reference: np.ndarray) -> float:
    return float(np.sqrt(np.mean(error * error)) / np.max(np.abs(reference)))


def write_csv(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "lame_stress_convergence.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {out_path}")


def print_table(rows: list[dict[str, float]]) -> None:
    by_case = {}
    for row in rows:
        by_case.setdefault(row["angular_divisions"], {})[row["element"]] = row

    print("Lame stress convergence, quarter thick cylinder, plane strain")
    print("ang div  DOF curved/H8/H20   hoop err curved/H8/H20   VM err curved/H8/H20")
    for angular_divisions in sorted(by_case):
        curved = by_case[angular_divisions]["curved_sector"]
        h8 = by_case[angular_divisions]["H8"]
        h20 = by_case[angular_divisions]["H20"]
        print(
            f"{angular_divisions:>7d}  "
            f"{curved['dof']:>4d}/{h8['dof']:>4d}/{h20['dof']:>4d}   "
            f"{curved['sigma_theta_error']:>10.3e} / "
            f"{h8['sigma_theta_error']:>10.3e} / "
            f"{h20['sigma_theta_error']:>10.3e}   "
            f"{curved['von_mises_error']:>10.3e} / "
            f"{h8['von_mises_error']:>10.3e} / "
            f"{h20['von_mises_error']:>10.3e}"
        )


def save_plot(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "lame_stress_convergence.png"

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), constrained_layout=True)
    plot_metric(axes[0], rows, "sigma_theta_error", "hoop stress error")
    plot_metric(axes[1], rows, "von_mises_error", "von Mises stress error")
    fig.savefig(out_path, dpi=180)
    print(f"saved: {out_path}")


def plot_metric(ax, rows: list[dict[str, float]], key: str, title: str) -> None:
    styles = {
        "curved_sector": {"marker": "o", "label": "curved sector"},
        "H8": {"marker": "s", "label": "H8"},
        "H20": {"marker": "^", "label": "H20"},
    }
    for element, style in styles.items():
        data = [row for row in rows if row["element"] == element]
        data.sort(key=lambda row: row["dof"])
        ax.plot([row["dof"] for row in data], [row[key] for row in data], linewidth=2.0, **style)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total displacement DOF")
    ax.set_ylabel("relative RMS error")
    ax.set_title(title)
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax.legend()


if __name__ == "__main__":
    main()
