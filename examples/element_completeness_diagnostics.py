from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    SolidMaterial,
    annular_sector_solid_mesh,
    assemble_stiffness,
    element_results,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
)


def main() -> None:
    params = dict(
        inner_radius=0.7,
        outer_radius=1.3,
        height=0.6,
        radial_divisions=1,
        angular_divisions=1,
        axial_divisions=1,
        theta_start=0.1,
        theta_end=0.9,
        z_bottom=-0.2,
    )
    material = SolidMaterial(young_modulus=1000.0, poisson_ratio=0.25)

    rows = []
    for element_name, factory in (
        ("curved_sector", annular_sector_solid_mesh),
        ("H8", h8_annular_sector_solid_mesh),
        ("H20", h20_annular_sector_solid_mesh),
    ):
        mesh = factory(**params)
        K = assemble_stiffness(mesh, material.D).toarray()
        rows.append(
            {
                "element": element_name,
                "dof": K.shape[0],
                "near_zero_eigenvalues": near_zero_eigenvalue_count(K),
                "max_translation_energy": max_translation_energy(mesh, K),
                "max_rotation_energy": max_rotation_energy(mesh, K),
                "constant_strain_error": constant_strain_error(mesh, material),
            }
        )

    write_csv(rows)
    write_latex(rows)
    print_table(rows)


def near_zero_eigenvalue_count(K: np.ndarray, relative_tolerance: float = 1.0e-10) -> int:
    symmetric = 0.5 * (K + K.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    return int(np.sum(np.abs(eigenvalues) <= relative_tolerance * scale))


def max_translation_energy(mesh, K: np.ndarray) -> float:
    values = []
    for direction in np.eye(3):
        mode = np.tile(direction, len(mesh.nodes))
        values.append(normalized_energy(K, mode))
    return max(values)


def max_rotation_energy(mesh, K: np.ndarray) -> float:
    values = []
    coords = np.asarray(mesh.nodes, dtype=float)
    for omega in np.eye(3):
        mode = np.cross(np.tile(omega, (len(coords), 1)), coords).reshape(-1)
        values.append(normalized_energy(K, mode))
    return max(values)


def normalized_energy(K: np.ndarray, mode: np.ndarray) -> float:
    symmetric = 0.5 * (K + K.T)
    eigen_scale = max(float(np.max(np.linalg.eigvalsh(symmetric))), 1.0)
    mode_scale = max(float(mode @ mode), 1.0)
    return float(abs(mode @ K @ mode) / (eigen_scale * mode_scale))


def constant_strain_error(mesh, material: SolidMaterial) -> float:
    expected = np.array([0.01, -0.02, 0.03, 0.04, -0.05, 0.06], dtype=float)
    coords = np.asarray(mesh.nodes, dtype=float)
    displacement = np.zeros_like(coords)
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]
    displacement[:, 0] = expected[0] * x + 0.5 * expected[3] * y + 0.5 * expected[5] * z
    displacement[:, 1] = expected[1] * y + 0.5 * expected[3] * x + 0.5 * expected[4] * z
    displacement[:, 2] = expected[2] * z + 0.5 * expected[4] * y + 0.5 * expected[5] * x
    values = element_results(mesh, displacement.reshape(-1), material.D)
    strain = values["strain"][0]
    return float(np.linalg.norm(strain - expected) / np.linalg.norm(expected))


def write_csv(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "element_completeness_diagnostics.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_latex(rows: list[dict[str, float]]) -> None:
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\hline",
        (
            r"Element & DOF & Zero eig. & "
            r"$\hat{E}_{trans}$ & $\hat{E}_{rot}$ & $e_{patch}$ \\"
        ),
        r"\hline",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    label(row["element"]),
                    str(int(row["dof"])),
                    str(int(row["near_zero_eigenvalues"])),
                    f"{row['max_translation_energy']:.3e}",
                    f"{row['max_rotation_energy']:.3e}",
                    f"{row['constant_strain_error']:.3e}",
                ]
            )
            + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path = ROOT / "output" / "element_completeness_diagnostics_table.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def print_table(rows: list[dict[str, float]]) -> None:
    print("Single-element completeness diagnostics")
    print("element        DOF  zero eig  max trans energy  max rot energy  patch error")
    for row in rows:
        print(
            f"{row['element']:<14}"
            f"{int(row['dof']):>5d}"
            f"{int(row['near_zero_eigenvalues']):>10d}"
            f"{row['max_translation_energy']:>18.3e}"
            f"{row['max_rotation_energy']:>16.3e}"
            f"{row['constant_strain_error']:>13.3e}"
        )


def label(element: str) -> str:
    if element == "curved_sector":
        return "Proposed"
    return element


if __name__ == "__main__":
    main()
