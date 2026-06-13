from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import PlaneStressMaterial, SectorGeometry, SectorSolidGeometry, SolidMaterial
from plate_element.sector import (
    sector_area,
    sector_jacobian_matrix,
    sector_physical_coordinates,
    sector_stiffness,
    sector_strain,
)
from plate_element.solid import (
    sector_solid_jacobian_matrix,
    sector_solid_physical_coordinates,
    sector_solid_stiffness,
    sector_solid_strain,
    sector_solid_volume,
)


def main() -> None:
    rows = [two_dimensional_diagnostics(), three_dimensional_diagnostics()]
    write_csv(rows)
    write_latex(rows)
    print_table(rows)


def two_dimensional_diagnostics() -> dict[str, float | str]:
    geometry = SectorGeometry(
        center=(0.25, -0.4),
        radius=1.7,
        theta_start=0.15,
        theta_end=1.35,
    )
    material = PlaneStressMaterial(young_modulus=1000.0, poisson_ratio=0.25)
    K = sector_stiffness(geometry, material.D)
    nodes = np.array(
        [
            geometry.center,
            sector_physical_coordinates(1.0, 0.0, geometry),
            sector_physical_coordinates(1.0, 1.0, geometry),
        ],
        dtype=float,
    )
    area_error = relative_error(integrated_area(geometry), sector_area(geometry))

    translations = [
        np.tile([1.0, 0.0], 3),
        np.tile([0.0, 1.0], 3),
    ]
    rotation = rigid_rotation_2d(nodes)
    A = np.array([[0.011, 0.004], [-0.002, -0.007]], dtype=float)
    element_u = (nodes @ A.T).reshape(-1)
    exact = np.array([A[0, 0], A[1, 1], A[0, 1] + A[1, 0]])
    strain = sector_strain(0.53, 0.41, geometry, element_u)

    return {
        "cell": "2D collapsed sector",
        "measure_error": area_error,
        "translation_energy": max(normalized_energy(K, mode) for mode in translations),
        "rotation_energy": normalized_energy(K, rotation),
        "patch_error": relative_norm(strain - exact, exact),
    }


def three_dimensional_diagnostics() -> dict[str, float | str]:
    geometry = SectorSolidGeometry(
        center=(0.25, -0.4),
        radius=1.7,
        theta_start=0.15,
        theta_end=1.35,
        z_bottom=-0.2,
        z_top=0.9,
    )
    material = SolidMaterial(young_modulus=1000.0, poisson_ratio=0.25)
    K = sector_solid_stiffness(geometry, material.D)
    natural_nodes = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
    ]
    nodes = np.asarray(
        [sector_solid_physical_coordinates(*natural, geometry) for natural in natural_nodes],
        dtype=float,
    )
    volume_error = relative_error(integrated_volume(geometry), sector_solid_volume(geometry))

    translations = [
        np.tile([1.0, 0.0, 0.0], 6),
        np.tile([0.0, 1.0, 0.0], 6),
        np.tile([0.0, 0.0, 1.0], 6),
    ]
    rotations = [rigid_rotation_3d(nodes, axis) for axis in np.eye(3)]
    H = np.array(
        [
            [0.011, 0.004, -0.003],
            [-0.002, -0.007, 0.005],
            [0.006, -0.001, 0.009],
        ],
        dtype=float,
    )
    element_u = (nodes @ H.T).reshape(-1)
    exact = np.array(
        [
            H[0, 0],
            H[1, 1],
            H[2, 2],
            H[0, 1] + H[1, 0],
            H[1, 2] + H[2, 1],
            H[2, 0] + H[0, 2],
        ]
    )
    strain = sector_solid_strain(0.53, 0.41, 0.37, geometry, element_u)

    return {
        "cell": "3D collapsed sector solid",
        "measure_error": volume_error,
        "translation_energy": max(normalized_energy(K, mode) for mode in translations),
        "rotation_energy": max(normalized_energy(K, mode) for mode in rotations),
        "patch_error": relative_norm(strain - exact, exact),
    }


def integrated_area(geometry: SectorGeometry) -> float:
    points, weights = unit_gauss(5)
    value = 0.0
    for rho, wr in zip(points, weights):
        for eta, wt in zip(points, weights):
            _, detJ = sector_jacobian_matrix(float(rho), float(eta), geometry)
            value += wr * wt * detJ
    return float(value)


def integrated_volume(geometry: SectorSolidGeometry) -> float:
    points, weights = unit_gauss(5)
    value = 0.0
    for rho, wr in zip(points, weights):
        for eta, wt in zip(points, weights):
            for zeta, wz in zip(points, weights):
                _, detJ = sector_solid_jacobian_matrix(
                    float(rho), float(eta), float(zeta), geometry
                )
                value += wr * wt * wz * detJ
    return float(value)


def unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def rigid_rotation_2d(nodes: np.ndarray) -> np.ndarray:
    mode = np.zeros(2 * len(nodes), dtype=float)
    mode[0::2] = -nodes[:, 1]
    mode[1::2] = nodes[:, 0]
    return mode


def rigid_rotation_3d(nodes: np.ndarray, omega: np.ndarray) -> np.ndarray:
    return np.cross(np.asarray(omega, dtype=float), nodes).reshape(-1)


def normalized_energy(K: np.ndarray, mode: np.ndarray) -> float:
    values = np.linalg.eigvalsh(K)
    scale = max(float(values[-1]), 1.0)
    denominator = scale * float(mode @ mode)
    if denominator == 0.0:
        return 0.0
    return abs(float(mode @ K @ mode)) / denominator


def relative_error(value: float, exact: float) -> float:
    return abs(float(value) - float(exact)) / max(abs(float(exact)), 1.0e-30)


def relative_norm(error: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(error) / max(np.linalg.norm(reference), 1.0e-30))


def write_csv(rows: list[dict[str, float | str]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "center_cell_diagnostics.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_latex(rows: list[dict[str, float | str]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "center_cell_diagnostics_table.tex"
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"Cell & Measure error & Translation energy & Rotation energy & Patch error \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['cell']} & "
            f"{float(row['measure_error']):.3e} & "
            f"{float(row['translation_energy']):.3e} & "
            f"{float(row['rotation_energy']):.3e} & "
            f"{float(row['patch_error']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def print_table(rows: list[dict[str, float | str]]) -> None:
    print("Center-cell diagnostics")
    print("cell                         measure      trans       rot       patch")
    for row in rows:
        print(
            f"{row['cell']:<28}"
            f"{float(row['measure_error']):>10.3e}"
            f"{float(row['translation_energy']):>11.3e}"
            f"{float(row['rotation_energy']):>10.3e}"
            f"{float(row['patch_error']):>10.3e}"
        )


if __name__ == "__main__":
    main()
