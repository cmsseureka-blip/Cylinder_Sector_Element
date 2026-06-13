from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorSolidGeometry,
    AnnularSectorTrigSolidGeometry,
    SolidMaterial,
    annular_sector_solid_mesh,
    annular_sector_solid_physical_coordinates,
    annular_sector_trig_solid_mesh,
    annular_sector_trig_solid_shape_functions,
    assemble_stiffness,
    element_results,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
    h20_shape_functions,
    inner_cylindrical_pressure_load,
    lame_plane_strain_displacement,
    lame_plane_strain_stress,
    solve_dirichlet,
    von_mises_3d,
)
from compare_lame_pressure_solid import plane_strain_quarter_constraints  # noqa: E402


MeshFactory = Callable[..., object]


def main() -> None:
    out_dir = ROOT / "output" / "trig_sector_candidate"
    out_dir.mkdir(parents=True, exist_ok=True)
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    diagnostics = run_single_element_diagnostics(material)
    write_csv(diagnostics, out_dir / "single_element_diagnostics.csv")
    write_diagnostics_markdown(diagnostics, out_dir / "single_element_diagnostics.md")
    print_diagnostics(diagnostics)

    lame_rows = run_lame_benchmark(material)
    write_csv(lame_rows, out_dir / "lame_candidate_comparison.csv")
    write_lame_markdown(lame_rows, out_dir / "lame_candidate_comparison.md")
    save_lame_plot(lame_rows, out_dir / "lame_candidate_comparison.png")
    print_lame_summary(lame_rows)


def element_cases() -> tuple[tuple[str, MeshFactory], ...]:
    return (
        ("proposed8", annular_sector_solid_mesh),
        ("trig12", annular_sector_trig_solid_mesh),
        ("H8", h8_annular_sector_solid_mesh),
        ("H20", h20_annular_sector_solid_mesh),
    )


def run_single_element_diagnostics(material: SolidMaterial) -> list[dict[str, float | str | int]]:
    params = dict(
        inner_radius=0.5,
        outer_radius=1.0,
        height=0.25,
        radial_divisions=1,
        angular_divisions=1,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    target_strain = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])

    rows: list[dict[str, float | str | int]] = []
    for label, factory in element_cases():
        mesh = factory(**params)
        K = assemble_stiffness(mesh, material.D)
        dense = K.toarray()
        eigvals = np.linalg.eigvalsh(dense)
        eigmax = float(np.max(np.abs(eigvals)))
        zero_modes = int(np.sum(np.abs(eigvals) <= 1e-8 * eigmax))

        translation_energy = max(
            normalized_energy(dense, mode_vector(mesh.nodes, "tx")),
            normalized_energy(dense, mode_vector(mesh.nodes, "ty")),
            normalized_energy(dense, mode_vector(mesh.nodes, "tz")),
        )
        rotation_energy = max(
            normalized_energy(dense, mode_vector(mesh.nodes, "rx")),
            normalized_energy(dense, mode_vector(mesh.nodes, "ry")),
            normalized_energy(dense, mode_vector(mesh.nodes, "rz")),
        )

        u_patch = constant_strain_displacement(mesh.nodes, target_strain)
        computed = element_results(mesh, u_patch.reshape(-1), material.D)["strain"][0]
        patch_error = float(
            np.linalg.norm(computed - target_strain) / max(1.0e-30, np.linalg.norm(target_strain))
        )
        rows.append(
            {
                "element": label,
                "nodes": len(mesh.nodes),
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "zero_modes": zero_modes,
                "translation_energy": translation_energy,
                "rotation_energy": rotation_energy,
                "patch_error": patch_error,
            }
        )
    return rows


def mode_vector(nodes: np.ndarray, mode: str) -> np.ndarray:
    xyz = np.asarray(nodes, dtype=float)
    u = np.zeros_like(xyz)
    if mode == "tx":
        u[:, 0] = 1.0
    elif mode == "ty":
        u[:, 1] = 1.0
    elif mode == "tz":
        u[:, 2] = 1.0
    elif mode == "rx":
        u[:, 1] = -xyz[:, 2]
        u[:, 2] = xyz[:, 1]
    elif mode == "ry":
        u[:, 0] = xyz[:, 2]
        u[:, 2] = -xyz[:, 0]
    elif mode == "rz":
        u[:, 0] = -xyz[:, 1]
        u[:, 1] = xyz[:, 0]
    else:
        raise ValueError(f"unknown mode: {mode}")
    return u.reshape(-1)


def normalized_energy(K: np.ndarray, d: np.ndarray) -> float:
    numerator = abs(float(d @ (K @ d)))
    eigmax = float(np.max(np.abs(np.linalg.eigvalsh(K))))
    denominator = eigmax * float(d @ d)
    return numerator / denominator


def constant_strain_displacement(nodes: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, ezz, gxy, gyz, gzx = strain
    xyz = np.asarray(nodes, dtype=float)
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    u = np.zeros_like(xyz)
    u[:, 0] = exx * x + 0.5 * gxy * y + 0.5 * gzx * z
    u[:, 1] = eyy * y + 0.5 * gxy * x + 0.5 * gyz * z
    u[:, 2] = ezz * z + 0.5 * gyz * y + 0.5 * gzx * x
    return u


def run_lame_benchmark(material: SolidMaterial) -> list[dict[str, float | str | int]]:
    base = dict(
        inner_radius=0.5,
        outer_radius=1.0,
        height=0.25,
        radial_divisions=12,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    pressure = 5.0e6
    rows: list[dict[str, float | str | int]] = []
    for angular_divisions in [1, 2, 4, 8, 16]:
        for label, factory in element_cases():
            mesh = factory(**base, angular_divisions=angular_divisions)
            result = solve_lame(mesh, material, pressure, base)
            rows.append(
                {
                    "element": label,
                    "angular_divisions": angular_divisions,
                    "nodes": len(mesh.nodes),
                    "elements": len(mesh.elements),
                    "dof": mesh.dofs_per_node * len(mesh.nodes),
                    **result,
                }
            )
    return rows


def solve_lame(mesh, material: SolidMaterial, pressure: float, params: dict) -> dict[str, float]:
    K = assemble_stiffness(mesh, material.D)
    loads = inner_cylindrical_pressure_load(mesh, pressure)
    result = solve_dirichlet(K, loads, plane_strain_quarter_constraints(mesh))
    displacement = result.displacement.reshape((-1, 3))

    center = np.asarray(mesh.metadata["center"], dtype=float)
    rel = mesh.nodes[:, :2] - center
    radii = np.linalg.norm(rel, axis=1)
    radial_dirs = np.zeros_like(displacement)
    radial_dirs[:, :2] = rel / radii[:, None]
    radial_u = np.sum(displacement * radial_dirs, axis=1)
    exact_u = lame_plane_strain_displacement(
        radii,
        params["inner_radius"],
        params["outer_radius"],
        pressure,
        material.young_modulus,
        material.poisson_ratio,
    )
    displacement_error = relative_rms(radial_u - exact_u, exact_u)

    values = element_results(mesh, result.displacement, material.D)
    centers = element_center_coordinates(mesh)
    center_rel = centers[:, :2] - center
    center_radii = np.linalg.norm(center_rel, axis=1)
    theta = np.arctan2(center_rel[:, 1], center_rel[:, 0])
    cylindrical = cartesian_to_cylindrical_stress(values["stress"], theta)
    exact = lame_plane_strain_stress(
        center_radii,
        params["inner_radius"],
        params["outer_radius"],
        pressure,
        material.poisson_ratio,
    )
    exact_cartesian = cylindrical_to_cartesian_stress(exact, theta)
    exact_vm = von_mises_3d(exact_cartesian)

    return {
        "displacement_error": displacement_error,
        "sigma_R_error": relative_rms(cylindrical[:, 0] - exact[:, 0], exact[:, 0]),
        "sigma_theta_error": relative_rms(cylindrical[:, 1] - exact[:, 1], exact[:, 1]),
        "von_mises_error": relative_rms(values["von_mises"] - exact_vm, exact_vm),
    }


def element_center_coordinates(mesh) -> np.ndarray:
    centers = []
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        element_type = mesh.element_type.upper()
        if element_type == "ANNULAR_SECTOR_SOLID":
            geometry = AnnularSectorSolidGeometry.from_nodes(center, coords)
            centers.append(annular_sector_solid_physical_coordinates(0.5, 0.5, 0.5, geometry))
        elif element_type == "ANNULAR_SECTOR_TRIG_SOLID":
            geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
            N = annular_sector_trig_solid_shape_functions(0.5, 0.5, 0.5, geometry.angle)
            centers.append(N @ coords)
        elif element_type == "H8":
            centers.append(np.mean(coords, axis=0))
        elif element_type == "H20":
            centers.append(h20_shape_functions(0.0, 0.0, 0.0) @ coords)
        else:
            raise ValueError(f"unsupported element type: {mesh.element_type}")
    return np.asarray(centers, dtype=float)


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


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_diagnostics_markdown(rows: list[dict], path: Path) -> None:
    lines = [
        "# Trigonometric Sector Candidate Diagnostics",
        "",
        "| Element | DOF | zero modes | translation energy | rotation energy | patch error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['element']} | {row['dof']} | {row['zero_modes']} | "
            f"{row['translation_energy']:.3e} | {row['rotation_energy']:.3e} | "
            f"{row['patch_error']:.3e} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


def write_lame_markdown(rows: list[dict], path: Path) -> None:
    lines = [
        "# Lame Benchmark Comparison with Trigonometric Sector Candidate",
        "",
        "| Ntheta | Element | DOF | eu | e_sigma_R | e_sigma_theta | e_vm |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['angular_divisions']} | {row['element']} | {row['dof']} | "
            f"{row['displacement_error']:.3e} | {row['sigma_R_error']:.3e} | "
            f"{row['sigma_theta_error']:.3e} | {row['von_mises_error']:.3e} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


def save_lame_plot(rows: list[dict], path: Path) -> None:
    metrics = [
        ("displacement_error", r"$e_u$"),
        ("sigma_theta_error", r"$e_{\theta}$"),
        ("von_mises_error", r"$e_{vm}$"),
    ]
    styles = {
        "proposed8": {"marker": "o", "label": "proposed8"},
        "trig12": {"marker": "D", "label": "trig12"},
        "H8": {"marker": "s", "label": "H8"},
        "H20": {"marker": "^", "label": "H20"},
    }
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True)
    for ax, (metric, title) in zip(axes, metrics):
        for element, style in styles.items():
            data = [row for row in rows if row["element"] == element]
            data.sort(key=lambda row: row["dof"])
            ax.plot([row["dof"] for row in data], [row[metric] for row in data], linewidth=2.0, **style)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("total displacement DOF")
        ax.set_ylabel("relative RMS error")
        ax.set_title(title)
        ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    axes[0].legend()
    fig.suptitle("Lame benchmark: trigonometric sector candidate")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"saved: {path}")


def print_diagnostics(rows: list[dict]) -> None:
    print("\nSingle-element diagnostics")
    print("element      dof zero  trans_energy   rot_energy     patch_error")
    for row in rows:
        print(
            f"{row['element']:<10} {row['dof']:>4} {row['zero_modes']:>4} "
            f"{row['translation_energy']:>12.3e} {row['rotation_energy']:>12.3e} "
            f"{row['patch_error']:>12.3e}"
        )


def print_lame_summary(rows: list[dict]) -> None:
    print("\nLame benchmark summary")
    print("Ntheta element      dof       eu        e_sigma_R  e_theta    e_vm")
    for row in rows:
        print(
            f"{row['angular_divisions']:>6} {row['element']:<10} {row['dof']:>5} "
            f"{row['displacement_error']:>9.3e} {row['sigma_R_error']:>9.3e} "
            f"{row['sigma_theta_error']:>9.3e} {row['von_mises_error']:>9.3e}"
        )


if __name__ == "__main__":
    main()
