from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from compare_lame_pressure_solid import plane_strain_quarter_constraints  # noqa: E402
from plate_element import (  # noqa: E402
    AnnularSectorTrigSolidGeometry,
    SolidMaterial,
    annular_sector_trig_solid_mesh,
    annular_sector_trig_solid_shape_functions,
    annular_sector_trig_solid_stiffness,
    element_results,
    lame_plane_strain_displacement,
    lame_plane_strain_stress,
    solve_dirichlet,
    von_mises_3d,
)
from plate_element.sector import trig_angular_shape_functions  # noqa: E402
from plate_element.solver import element_dofs  # noqa: E402


OUT_DIR = ROOT / "output" / "trig_sector_candidate"
TARGET_STRAIN = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    patch_rows = run_multi_element_patch(material)
    write_csv(patch_rows, OUT_DIR / "multi_element_patch.csv")
    write_multi_patch_table(patch_rows, OUT_DIR / "multi_element_patch_table.tex")

    angle_rows = run_sector_angle_sensitivity(material)
    write_csv(angle_rows, OUT_DIR / "sector_angle_sensitivity.csv")
    write_angle_table(angle_rows, OUT_DIR / "sector_angle_sensitivity_table.tex")

    quad_rows = run_quadrature_sensitivity(material)
    write_csv(quad_rows, OUT_DIR / "quadrature_sensitivity.csv")
    write_quadrature_table(quad_rows, OUT_DIR / "quadrature_sensitivity_table.tex")

    print("multi-element patch")
    for row in patch_rows:
        print(row)
    print("sector angle sensitivity")
    for row in angle_rows:
        print(row)
    print("quadrature sensitivity")
    for row in quad_rows:
        print(row)


def run_multi_element_patch(material: SolidMaterial) -> list[dict[str, float | int | str]]:
    cases = [
        ("single offset", 1, 1, 0.37, 0.37 + np.pi / 3.0),
        ("radial split", 3, 1, 0.37, 0.37 + np.pi / 3.0),
        ("angular split", 2, 4, -0.41, -0.41 + np.pi / 2.0),
        ("mixed patch", 3, 5, 0.22, 0.22 + 0.80 * np.pi),
    ]
    rows: list[dict[str, float | int | str]] = []
    for label, radial, angular, theta_start, theta_end in cases:
        mesh = annular_sector_trig_solid_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            height=0.25,
            radial_divisions=radial,
            angular_divisions=angular,
            axial_divisions=2,
            theta_start=theta_start,
            theta_end=theta_end,
        )
        K = assemble_trig_stiffness(mesh, material.D, quadrature_order=4).toarray()
        u_patch = constant_strain_displacement(mesh.nodes, TARGET_STRAIN).reshape(-1)
        strains = element_results(mesh, u_patch, material.D)["strain"]
        strain_errors = np.linalg.norm(strains - TARGET_STRAIN[None, :], axis=1) / np.linalg.norm(
            TARGET_STRAIN
        )
        rotation_energy = max(
            normalized_energy(K, mode_vector(mesh.nodes, "rx")),
            normalized_energy(K, mode_vector(mesh.nodes, "ry")),
            normalized_energy(K, mode_vector(mesh.nodes, "rz")),
        )
        rows.append(
            {
                "case": label,
                "radial_divisions": radial,
                "angular_divisions": angular,
                "elements": len(mesh.elements),
                "dof": 3 * len(mesh.nodes),
                "rotation_energy": rotation_energy,
                "max_patch_error": float(np.max(strain_errors)),
            }
        )
    return rows


def run_sector_angle_sensitivity(material: SolidMaterial) -> list[dict[str, float | str]]:
    angle_cases = [
        (r"$\pi/2$", 0.5 * np.pi),
        (r"$\pi/4$", 0.25 * np.pi),
        (r"$\pi/8$", 0.125 * np.pi),
        (r"$\pi/16$", 0.0625 * np.pi),
        (r"$\pi/32$", np.pi / 32.0),
    ]
    rows: list[dict[str, float | str]] = []
    for label, angle in angle_cases:
        theta_start = 0.31
        theta_end = theta_start + angle
        s = np.linspace(0.0, 1.0, 501)
        psi = trig_angular_shape_functions(s, angle)
        theta_nodes = theta_start + angle * np.array([0.0, 0.5, 1.0])
        theta = theta_start + angle * s
        partition_error = float(np.max(np.abs(np.sum(psi, axis=1) - 1.0)))
        cos_error = float(np.max(np.abs(psi @ np.cos(theta_nodes) - np.cos(theta))))
        sin_error = float(np.max(np.abs(psi @ np.sin(theta_nodes) - np.sin(theta))))
        reproduction_error = max(cos_error, sin_error)
        basis_matrix = np.vstack(
            [
                np.ones(3),
                np.cos(theta_nodes),
                np.sin(theta_nodes),
            ]
        )
        basis_condition = float(np.linalg.cond(basis_matrix))

        mesh = annular_sector_trig_solid_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            height=0.25,
            radial_divisions=1,
            angular_divisions=1,
            axial_divisions=1,
            theta_start=theta_start,
            theta_end=theta_end,
        )
        K = assemble_trig_stiffness(mesh, material.D, quadrature_order=4).toarray()
        eigvals = np.linalg.eigvalsh(K)
        eigmax = float(np.max(np.abs(eigvals)))
        nonzero = np.abs(eigvals) > 1.0e-8 * eigmax
        stiffness_condition = float(eigmax / np.min(np.abs(eigvals[nonzero])))
        rotation_energy = max(
            normalized_energy(K, mode_vector(mesh.nodes, "rx")),
            normalized_energy(K, mode_vector(mesh.nodes, "ry")),
            normalized_energy(K, mode_vector(mesh.nodes, "rz")),
        )
        u_patch = constant_strain_displacement(mesh.nodes, TARGET_STRAIN).reshape(-1)
        strain = element_results(mesh, u_patch, material.D)["strain"][0]
        patch_error = float(np.linalg.norm(strain - TARGET_STRAIN) / np.linalg.norm(TARGET_STRAIN))
        rows.append(
            {
                "angle_label": label,
                "angle": angle,
                "basis_condition": basis_condition,
                "reproduction_error": reproduction_error,
                "stiffness_condition": stiffness_condition,
                "rotation_energy": rotation_energy,
                "patch_error": patch_error,
                "partition_error": partition_error,
            }
        )
    return rows


def run_quadrature_sensitivity(material: SolidMaterial) -> list[dict[str, float | int]]:
    mesh = annular_sector_trig_solid_mesh(
        inner_radius=0.5,
        outer_radius=1.0,
        height=0.25,
        radial_divisions=12,
        angular_divisions=1,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    params = {
        "inner_radius": 0.5,
        "outer_radius": 1.0,
        "pressure": 5.0e6,
    }
    rows: list[dict[str, float | int]] = []
    for stiffness_order, pressure_order in [(2, 2), (3, 3), (4, 4), (5, 5)]:
        K = assemble_trig_stiffness(mesh, material.D, quadrature_order=stiffness_order)
        loads = trig_inner_pressure_load(mesh, params["pressure"], quadrature_order=pressure_order)
        metrics = solve_lame_with_matrices(mesh, K, loads, material, params)
        rows.append(
            {
                "stiffness_order": stiffness_order,
                "pressure_order": pressure_order,
                **metrics,
            }
        )
    return rows


def assemble_trig_stiffness(mesh, D: np.ndarray, quadrature_order: int):
    ndof = 3 * len(mesh.nodes)
    K = lil_matrix((ndof, ndof), dtype=float)
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
        ke = annular_sector_trig_solid_stiffness(geometry, coords, D, quadrature_order)
        dofs = element_dofs(conn, 3)
        for a, ia in enumerate(dofs):
            for b, ib in enumerate(dofs):
                K[ia, ib] += ke[a, b]
    return K.tocsr()


def trig_inner_pressure_load(mesh, pressure: float, quadrature_order: int) -> np.ndarray:
    loads = np.zeros(3 * len(mesh.nodes), dtype=float)
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = unit_gauss(quadrature_order)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
        if not np.isclose(geometry.inner_radius, global_inner):
            continue
        local = np.zeros((12, 3), dtype=float)
        dA = geometry.inner_radius * geometry.angle * geometry.height
        for s, ws in zip(points, weights):
            theta = geometry.theta_start + geometry.angle * s
            radial = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
            for t, wt in zip(points, weights):
                N = annular_sector_trig_solid_shape_functions(0.0, s, t, geometry.angle)
                local += pressure * ws * wt * dA * N[:, None] * radial
        for local_id, node_id in enumerate(conn):
            i = int(node_id)
            loads[3 * i : 3 * i + 3] += local[local_id]
    return loads


def solve_lame_with_matrices(mesh, K, loads, material: SolidMaterial, params: dict[str, float]):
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
        params["pressure"],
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
        params["pressure"],
        material.poisson_ratio,
    )
    exact_cartesian = cylindrical_to_cartesian_stress(exact, theta)
    exact_vm = von_mises_3d(exact_cartesian)
    return {
        "displacement_error": displacement_error,
        "sigma_theta_error": relative_rms(cylindrical[:, 1] - exact[:, 1], exact[:, 1]),
        "von_mises_error": relative_rms(values["von_mises"] - exact_vm, exact_vm),
    }


def element_center_coordinates(mesh) -> np.ndarray:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    centers = []
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
        N = annular_sector_trig_solid_shape_functions(0.5, 0.5, 0.5, geometry.angle)
        centers.append(N @ coords)
    return np.asarray(centers, dtype=float)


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


def mode_vector(nodes: np.ndarray, mode: str) -> np.ndarray:
    xyz = np.asarray(nodes, dtype=float)
    u = np.zeros_like(xyz)
    if mode == "rx":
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


def unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def sci(value: float) -> str:
    if value == 0.0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10.0**exponent)
    return rf"${mantissa:.3f}\times10^{{{exponent}}}$"


def write_multi_patch_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l r r r r r}",
        r"\hline",
        r"Case & $N_R$ & $N_\theta$ & elements & $\widehat{E}_{rot}$ & $\max e_{patch}$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['case']} & {row['radial_divisions']} & {row['angular_divisions']} & "
            f"{row['elements']} & {sci(float(row['rotation_energy']))} & "
            f"{sci(float(row['max_patch_error']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


def write_angle_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l r r r r}",
        r"\hline",
        r"$\phi$ & $\kappa(\mathbf{A})$ & reproduction error & $\widehat{E}_{rot}$ & $e_{patch}$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['angle_label']} & {sci(float(row['basis_condition']))} & "
            f"{sci(float(row['reproduction_error']))} & {sci(float(row['rotation_energy']))} & "
            f"{sci(float(row['patch_error']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


def write_quadrature_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{r r r r r}",
        r"\hline",
        r"$n_K$ & $n_p$ & $e_u$ & $e_\theta$ & $e_{vm}$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['stiffness_order']} & {row['pressure_order']} & "
            f"{sci(float(row['displacement_error']))} & "
            f"{sci(float(row['sigma_theta_error']))} & "
            f"{sci(float(row['von_mises_error']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
