from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from compare_lame_pressure_solid import plane_strain_quarter_constraints  # noqa: E402
from plate_element import (  # noqa: E402
    AnnularSectorSolidGeometry,
    AnnularSectorTrigSolidGeometry,
    SolidMaterial,
    annular_sector_solid_B_matrix,
    annular_sector_solid_mesh,
    annular_sector_solid_physical_coordinates,
    annular_sector_trig_solid_B_matrix,
    annular_sector_trig_solid_mesh,
    annular_sector_trig_solid_shape_functions,
    assemble_stiffness,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
    h20_shape_functions,
    inner_cylindrical_pressure_load,
    lame_plane_strain_stress,
    solve_dirichlet,
)
from plate_element.hexahedron import h8_B_matrix, h20_B_matrix  # noqa: E402


OUT_DIR = ROOT / "output" / "trig_sector_candidate"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    rows = run_lame_l2_stress_error(material)
    write_csv(rows, OUT_DIR / "lame_l2_stress_error.csv")
    write_table(rows, OUT_DIR / "lame_l2_stress_error_table.tex")
    for row in rows:
        print(row)


def run_lame_l2_stress_error(material: SolidMaterial) -> list[dict[str, float | int | str]]:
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
    cases = (
        ("proposed8", annular_sector_solid_mesh),
        ("trig12", annular_sector_trig_solid_mesh),
        ("H8", h8_annular_sector_solid_mesh),
        ("H20", h20_annular_sector_solid_mesh),
    )
    rows: list[dict[str, float | int | str]] = []
    for angular_divisions in (1, 16):
        for element, factory in cases:
            mesh = factory(**base, angular_divisions=angular_divisions)
            K = assemble_stiffness(mesh, material.D)
            loads = inner_cylindrical_pressure_load(mesh, pressure)
            result = solve_dirichlet(K, loads, plane_strain_quarter_constraints(mesh))
            l2_error = stress_l2_error(mesh, result.displacement, material, pressure, base)
            rows.append(
                {
                    "angular_divisions": angular_divisions,
                    "element": element,
                    "dof": mesh.dofs_per_node * len(mesh.nodes),
                    "stress_l2_error": l2_error,
                }
            )
    return rows


def stress_l2_error(mesh, displacement, material: SolidMaterial, pressure: float, params: dict) -> float:
    numerator = 0.0
    denominator = 0.0
    weights = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    element_type = mesh.element_type.upper()

    if element_type in {"ANNULAR_SECTOR_SOLID", "ANNULAR_SECTOR_TRIG_SOLID"}:
        points, gauss_weights = unit_gauss(4)
    elif element_type == "H8":
        points, gauss_weights = leggauss(3)
    elif element_type == "H20":
        points, gauss_weights = leggauss(4)
    else:
        raise ValueError(f"unsupported element type: {mesh.element_type}")

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        local_u = displacement[element_dof_indices(conn, mesh.dofs_per_node)]
        geometry = None
        if element_type == "ANNULAR_SECTOR_SOLID":
            geometry = AnnularSectorSolidGeometry.from_nodes(center, coords)
        elif element_type == "ANNULAR_SECTOR_TRIG_SOLID":
            geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
        for a, wa in zip(points, gauss_weights):
            for b, wb in zip(points, gauss_weights):
                for c, wc in zip(points, gauss_weights):
                    if element_type == "ANNULAR_SECTOR_SOLID":
                        B, detJ = annular_sector_solid_B_matrix(float(a), float(b), float(c), geometry)
                        x = annular_sector_solid_physical_coordinates(float(a), float(b), float(c), geometry)
                    elif element_type == "ANNULAR_SECTOR_TRIG_SOLID":
                        B, detJ = annular_sector_trig_solid_B_matrix(
                            float(a), float(b), float(c), geometry, coords
                        )
                        N = annular_sector_trig_solid_shape_functions(float(a), float(b), float(c), geometry.angle)
                        x = N @ coords
                    elif element_type == "H8":
                        B, detJ = h8_B_matrix(coords, float(a), float(b), float(c))
                        N = h8_shape_functions(float(a), float(b), float(c))
                        x = N @ coords
                    else:
                        B, detJ = h20_B_matrix(coords, float(a), float(b), float(c))
                        N = h20_shape_functions(float(a), float(b), float(c))
                        x = N @ coords
                    sigma_h = material.D @ (B @ local_u)
                    sigma_ref = exact_lame_cartesian_stress(x, center, material, pressure, params)
                    diff = sigma_h - sigma_ref
                    weight = float(wa * wb * wc * detJ)
                    numerator += weight * float(np.sum(weights * diff * diff))
                    denominator += weight * float(np.sum(weights * sigma_ref * sigma_ref))
    return float(np.sqrt(numerator / denominator))


def h8_shape_functions(xi: float, eta: float, zeta: float) -> np.ndarray:
    signs = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    return 0.125 * (1.0 + signs[:, 0] * xi) * (1.0 + signs[:, 1] * eta) * (
        1.0 + signs[:, 2] * zeta
    )


def exact_lame_cartesian_stress(
    x: np.ndarray,
    center: np.ndarray,
    material: SolidMaterial,
    pressure: float,
    params: dict,
) -> np.ndarray:
    rel = np.asarray(x[:2], dtype=float) - center
    radius = float(np.linalg.norm(rel))
    theta = float(np.arctan2(rel[1], rel[0]))
    cylindrical = lame_plane_strain_stress(
        np.array([radius]),
        params["inner_radius"],
        params["outer_radius"],
        pressure,
        material.poisson_ratio,
    )[0]
    sr, st, sz = cylindrical
    c = np.cos(theta)
    s = np.sin(theta)
    sx = c * c * sr + s * s * st
    sy = s * s * sr + c * c * st
    txy = c * s * (sr - st)
    return np.array([sx, sy, sz, txy, 0.0, 0.0], dtype=float)


def element_dof_indices(conn: np.ndarray, dofs_per_node: int) -> np.ndarray:
    dofs = np.empty(dofs_per_node * len(conn), dtype=int)
    for offset in range(dofs_per_node):
        dofs[offset::dofs_per_node] = dofs_per_node * np.asarray(conn, dtype=int) + offset
    return dofs


def unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_table(rows: list[dict], path: Path) -> None:
    grouped: dict[int, dict[str, dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["angular_divisions"]), {})[str(row["element"])] = row
    lines = [
        r"\begin{tabular}{r l r r}",
        r"\hline",
        r"$N_\theta$ & Element & DOF & $e_{\sigma}^{L^2}$ \\",
        r"\hline",
    ]
    for ntheta in sorted(grouped):
        for element in ("proposed8", "trig12", "H8", "H20"):
            row = grouped[ntheta][element]
            lines.append(
                f"{ntheta} & {element} & {int(row['dof'])} & {sci(float(row['stress_l2_error']))} \\\\"
            )
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


def sci(value: float) -> str:
    if value == 0.0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / 10.0**exponent
    return rf"${mantissa:.3f}\times10^{{{exponent}}}$"


if __name__ == "__main__":
    main()
