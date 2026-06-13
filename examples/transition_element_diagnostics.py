from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    SolidMaterial,
    annular_sector_trig_solid_mesh,
    element_results,
    transition10_B_matrix,
    transition10_shape_functions,
    transition10_stiffness,
    transition10_strain,
)
from plate_element.hexahedron import h8_strain  # noqa: E402


OUT_DIR = ROOT / "output" / "transition_element"
TARGET_STRAIN = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])
ANGLE = 0.5 * np.pi


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    rows = [run_transition_diagnostic(material)]
    write_csv(rows, OUT_DIR / "transition10_diagnostics.csv")
    write_table(rows, OUT_DIR / "transition10_diagnostics_table.tex")
    for row in rows:
        print(row)


def run_transition_diagnostic(material: SolidMaterial) -> dict[str, float | str]:
    coords = transition10_demo_coords()
    K = transition10_stiffness(coords, material.D, ANGLE)
    u_patch = constant_strain_displacement(coords, TARGET_STRAIN).reshape(-1)
    strain_errors = []
    det_values = []
    points, _ = unit_gauss(4)
    for xi in points:
        for s in points:
            for t in points:
                B, detJ = transition10_B_matrix(coords, float(xi), float(s), float(t), ANGLE)
                strain = B @ u_patch
                strain_errors.append(
                    float(np.linalg.norm(strain - TARGET_STRAIN) / np.linalg.norm(TARGET_STRAIN))
                )
                det_values.append(detJ)

    return {
        "case": "transition10",
        "partition_error": partition_error(),
        "nodal_error": nodal_error(),
        "min_detJ": float(min(det_values)),
        "translation_energy": max(
            normalized_energy(K, translation_mode(coords, 0)),
            normalized_energy(K, translation_mode(coords, 1)),
            normalized_energy(K, translation_mode(coords, 2)),
        ),
        "rotation_energy": max(
            normalized_energy(K, rotation_mode(coords, "rx")),
            normalized_energy(K, rotation_mode(coords, "ry")),
            normalized_energy(K, rotation_mode(coords, "rz")),
        ),
        "transition_patch_error": float(max(strain_errors)),
        "mixed_patch_error": mixed_patch_error(material),
    }


def partition_error() -> float:
    values = []
    for xi in np.linspace(0.0, 1.0, 7):
        for s in np.linspace(0.0, 1.0, 7):
            for t in np.linspace(0.0, 1.0, 5):
                values.append(abs(float(np.sum(transition10_shape_functions(xi, s, t, ANGLE)) - 1.0)))
    return float(max(values))


def nodal_error() -> float:
    natural_nodes = [
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.5, 1.0),
        (0.0, 1.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
    ]
    values = []
    for node_id, natural in enumerate(natural_nodes):
        expected = np.zeros(10)
        expected[node_id] = 1.0
        values.append(float(np.max(np.abs(transition10_shape_functions(*natural, ANGLE) - expected))))
    return float(max(values))


def mixed_patch_error(material: SolidMaterial) -> float:
    trig_mesh = annular_sector_trig_solid_mesh(
        0.5,
        1.0,
        0.25,
        radial_divisions=1,
        angular_divisions=1,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=ANGLE,
    )
    trig_u = constant_strain_displacement(trig_mesh.nodes, TARGET_STRAIN)
    trig_strain = element_results(trig_mesh, trig_u.reshape(-1), material.D)["strain"][0]

    trans_coords = transition10_demo_coords()
    trans_u = constant_strain_displacement(trans_coords, TARGET_STRAIN)
    trans_strain = transition10_strain(trans_coords, trans_u.reshape(-1), ANGLE, 0.37, 0.43, 0.61)

    h8_coords = h8_patch_coords()
    h8_u = constant_strain_displacement(h8_coords, TARGET_STRAIN)
    h8_result = h8_strain(h8_coords, h8_u.reshape(-1), 0.1, -0.2, 0.3)

    errors = [
        np.linalg.norm(trig_strain - TARGET_STRAIN),
        np.linalg.norm(trans_strain - TARGET_STRAIN),
        np.linalg.norm(h8_result - TARGET_STRAIN),
    ]
    return float(max(errors) / np.linalg.norm(TARGET_STRAIN))


def transition10_demo_coords() -> np.ndarray:
    height = 0.25
    trig = np.array(
        [
            [1.0, 0.0],
            [np.sqrt(0.5), np.sqrt(0.5)],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    linear = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=float)
    bottom = np.vstack([trig, linear])
    top = bottom.copy()
    return np.vstack(
        [
            np.column_stack([bottom, np.zeros(5)]),
            np.column_stack([top, height * np.ones(5)]),
        ]
    )


def h8_patch_coords() -> np.ndarray:
    return np.array(
        [
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 0.0, 0.25],
            [3.0, 0.0, 0.25],
            [0.0, 3.0, 0.25],
            [0.0, 2.0, 0.25],
        ],
        dtype=float,
    )


def constant_strain_displacement(nodes: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, ezz, gxy, gyz, gzx = strain
    xyz = np.asarray(nodes, dtype=float)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    u = np.zeros_like(xyz)
    u[:, 0] = exx * x + 0.5 * gxy * y + 0.5 * gzx * z
    u[:, 1] = eyy * y + 0.5 * gxy * x + 0.5 * gyz * z
    u[:, 2] = ezz * z + 0.5 * gyz * y + 0.5 * gzx * x
    return u


def translation_mode(nodes: np.ndarray, axis: int) -> np.ndarray:
    u = np.zeros_like(np.asarray(nodes, dtype=float))
    u[:, axis] = 1.0
    return u.reshape(-1)


def rotation_mode(nodes: np.ndarray, mode: str) -> np.ndarray:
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
    lines = [
        r"\begin{tabular}{l r r r r r r r}",
        r"\hline",
        (
            r"Case & part. err. & nodal err. & $\min J$ & $\widehat{E}_{trans}$ & "
            r"$\widehat{E}_{rot}$ & $e_{patch}^{T10}$ & $e_{patch}^{mix}$ \\"
        ),
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['case']} & {sci(float(row['partition_error']))} & "
            f"{sci(float(row['nodal_error']))} & {sci(float(row['min_detJ']))} & "
            f"{sci(float(row['translation_energy']))} & {sci(float(row['rotation_energy']))} & "
            f"{sci(float(row['transition_patch_error']))} & {sci(float(row['mixed_patch_error']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}"]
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
