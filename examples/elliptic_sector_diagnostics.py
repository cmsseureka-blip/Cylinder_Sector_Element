from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    HomotheticEllipticSectorTrigSolidGeometry,
    SolidMaterial,
    annular_sector_trig_solid_shape_functions,
    assemble_stiffness,
    homothetic_elliptic_sector_trig_solid_B_matrix,
    homothetic_elliptic_sector_trig_solid_jacobian_matrix,
    homothetic_elliptic_sector_trig_solid_mesh,
    homothetic_elliptic_sector_trig_solid_physical_coordinates,
    inner_elliptic_pressure_load,
)


OUT_DIR = ROOT / "output" / "elliptic_sector_extension"
TARGET_STRAIN = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    rows = run_diagnostics(material)
    write_csv(rows, OUT_DIR / "elliptic_sector_diagnostics.csv")
    write_table(rows, OUT_DIR / "elliptic_sector_diagnostics_table.tex")
    for row in rows:
        print(row)


def run_diagnostics(material: SolidMaterial) -> list[dict[str, float | str]]:
    cases = [
        ("mild ellipse", 0.5, 0.35, 1.0, 0.70, 0.5 * np.pi),
        ("stronger ellipse", 0.5, 0.25, 1.0, 0.50, 0.5 * np.pi),
        ("small sector", 0.5, 0.35, 1.0, 0.70, 0.125 * np.pi),
    ]
    rows: list[dict[str, float | str]] = []
    for label, ai, bi, ao, bo, phi in cases:
        mesh = homothetic_elliptic_sector_trig_solid_mesh(
            ai,
            bi,
            ao,
            bo,
            height=0.25,
            radial_divisions=1,
            angular_divisions=1,
            axial_divisions=1,
            theta_start=0.0,
            theta_end=phi,
        )
        geometry = elliptic_geometry(mesh, 0)
        K = assemble_stiffness(mesh, material.D).toarray()
        rows.append(
            {
                "case": label,
                "phi": phi,
                "partition_error": partition_error(geometry),
                "geometry_error": geometry_error(mesh, geometry),
                "min_detJ": min_det_jacobian(geometry),
                "translation_energy": max(
                    normalized_energy(K, translation_mode(mesh.nodes, 0)),
                    normalized_energy(K, translation_mode(mesh.nodes, 1)),
                    normalized_energy(K, translation_mode(mesh.nodes, 2)),
                ),
                "rotation_energy": max(
                    normalized_energy(K, rotation_mode(mesh.nodes, "rx")),
                    normalized_energy(K, rotation_mode(mesh.nodes, "ry")),
                    normalized_energy(K, rotation_mode(mesh.nodes, "rz")),
                ),
                "patch_error": patch_error(geometry, mesh.nodes[mesh.elements[0]]),
                "pressure_resultant_error": pressure_resultant_error(mesh, pressure=5.0e6),
            }
        )
    return rows


def elliptic_geometry(mesh, element_index: int) -> HomotheticEllipticSectorTrigSolidGeometry:
    center = np.asarray(mesh.metadata["center"], dtype=float)
    ai, bi, ao, bo, theta_start, theta_end, z_bottom, z_top = mesh.metadata[
        "element_geometries"
    ][element_index]
    return HomotheticEllipticSectorTrigSolidGeometry(
        center=(float(center[0]), float(center[1])),
        inner_a=float(ai),
        inner_b=float(bi),
        outer_a=float(ao),
        outer_b=float(bo),
        theta_start=float(theta_start),
        theta_end=float(theta_end),
        z_bottom=float(z_bottom),
        z_top=float(z_top),
    )


def partition_error(geometry: HomotheticEllipticSectorTrigSolidGeometry) -> float:
    values = []
    for r in np.linspace(0.0, 1.0, 7):
        for s in np.linspace(0.0, 1.0, 7):
            for t in np.linspace(0.0, 1.0, 5):
                N = annular_sector_trig_solid_shape_functions(r, s, t, geometry.angle)
                values.append(abs(float(np.sum(N) - 1.0)))
    return float(max(values))


def geometry_error(mesh, geometry: HomotheticEllipticSectorTrigSolidGeometry) -> float:
    coords = mesh.nodes[mesh.elements[0]]
    scale = max(geometry.outer_a, geometry.outer_b, geometry.height)
    values = []
    for r in np.linspace(0.0, 1.0, 7):
        for s in np.linspace(0.0, 1.0, 7):
            for t in np.linspace(0.0, 1.0, 5):
                N = annular_sector_trig_solid_shape_functions(r, s, t, geometry.angle)
                interpolated = N @ coords
                exact = homothetic_elliptic_sector_trig_solid_physical_coordinates(
                    r, s, t, geometry
                )
                values.append(float(np.linalg.norm(interpolated - exact) / scale))
    return float(max(values))


def min_det_jacobian(geometry: HomotheticEllipticSectorTrigSolidGeometry) -> float:
    points, _ = unit_gauss(5)
    values = []
    for r in points:
        for s in points:
            for t in points:
                _, detJ = homothetic_elliptic_sector_trig_solid_jacobian_matrix(
                    float(r), float(s), float(t), geometry
                )
                values.append(detJ)
    return float(min(values))


def patch_error(
    geometry: HomotheticEllipticSectorTrigSolidGeometry,
    coords: np.ndarray,
) -> float:
    u = constant_strain_displacement(coords, TARGET_STRAIN).reshape(-1)
    points, _ = unit_gauss(4)
    values = []
    for r in points:
        for s in points:
            for t in points:
                B, _ = homothetic_elliptic_sector_trig_solid_B_matrix(
                    float(r), float(s), float(t), geometry
                )
                strain = B @ u
                values.append(float(np.linalg.norm(strain - TARGET_STRAIN) / np.linalg.norm(TARGET_STRAIN)))
    return float(max(values))


def pressure_resultant_error(mesh, pressure: float) -> float:
    loads = inner_elliptic_pressure_load(mesh, pressure, quadrature_order=8)
    resultant = loads.reshape((-1, 3)).sum(axis=0)
    theta_start = float(mesh.metadata["theta_start"])
    theta_end = float(mesh.metadata["theta_end"])
    ai = float(mesh.metadata["inner_a"])
    bi = float(mesh.metadata["inner_b"])
    hz = float(mesh.metadata["z_top"]) - float(mesh.metadata["z_bottom"])
    expected = pressure * hz * np.array(
        [
            bi * (np.sin(theta_end) - np.sin(theta_start)),
            ai * (np.cos(theta_start) - np.cos(theta_end)),
            0.0,
        ],
        dtype=float,
    )
    return float(np.linalg.norm(resultant - expected) / np.linalg.norm(expected))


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
        r"\begin{tabular}{l r r r r r r}",
        r"\hline",
        (
            r"Case & geom. err. & $\min J$ & $\widehat{E}_{trans}$ & "
            r"$\widehat{E}_{rot}$ & $e_{patch}$ & pressure err. \\"
        ),
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['case']} & {sci(float(row['geometry_error']))} & "
            f"{sci(float(row['min_detJ']))} & {sci(float(row['translation_energy']))} & "
            f"{sci(float(row['rotation_energy']))} & {sci(float(row['patch_error']))} & "
            f"{sci(float(row['pressure_resultant_error']))} \\\\"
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
