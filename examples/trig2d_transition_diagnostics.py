from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    DiskSectorTrigGeometry,
    PlaneStressMaterial,
    annular_sector_trig_mesh,
    disk_sector_trig_mesh,
)
from plate_element.elements import q4_B_matrix, q4_stiffness, q4_strain  # noqa: E402
from plate_element.sector import (  # noqa: E402
    AnnularSectorGeometry,
    AnnularSectorTrigGeometry,
    annular_sector_jacobian_matrix,
    annular_sector_physical_coordinates,
    annular_sector_trig_B_matrix,
    annular_sector_trig_shape_functions,
    annular_sector_trig_stiffness,
    annular_sector_trig_strain,
    disk_sector_trig_B_matrix,
    disk_sector_trig_area,
    disk_sector_trig_shape_functions,
    disk_sector_trig_stiffness,
    disk_sector_trig_strain,
    trig_angular_shape_derivatives,
    trig_angular_shape_functions,
)
from plate_element.transition import (  # noqa: E402
    transition5_B_matrix,
    transition5_shape_functions,
    transition5_stiffness,
)


OUT_DIR = ROOT / "output" / "trig2d_transition"
ANGLE = 0.5 * np.pi
TARGET_STRAIN = np.array([1.0e-3, -2.0e-4, 7.0e-4])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    rows = [ds4_diagnostics(material), trig6_diagnostics(material)]
    write_csv(rows, OUT_DIR / "trig6_diagnostics.csv")
    write_trig6_table(rows, OUT_DIR / "trig6_diagnostics_table.tex")

    ablation_rows = angular_ablation_rows()
    write_csv(ablation_rows, OUT_DIR / "angular_basis_ablation_2d.csv")
    write_ablation_table(ablation_rows, OUT_DIR / "angular_basis_ablation_2d_table.tex")

    consistency_rows = angular_space_consistency_rows(material)
    write_csv(consistency_rows, OUT_DIR / "angular_space_consistency_ablation.csv")
    write_angular_space_consistency_table(
        consistency_rows,
        OUT_DIR / "angular_space_consistency_ablation_table.tex",
    )

    local_cell_rows = [c5_diagnostics(material)]
    write_csv(local_cell_rows, OUT_DIR / "c5_diagnostics.csv")
    write_c5_c6_table(local_cell_rows, OUT_DIR / "c5_diagnostics_table.tex")

    for row in rows + ablation_rows + consistency_rows + local_cell_rows:
        print(row)


def trig6_diagnostics(material: PlaneStressMaterial) -> dict[str, float | str]:
    mesh = annular_sector_trig_mesh(
        0.5,
        1.0,
        radial_divisions=1,
        angular_divisions=1,
        theta_start=0.0,
        theta_end=ANGLE,
    )
    coords = mesh.nodes[mesh.elements[0]]
    geometry = AnnularSectorTrigGeometry.from_nodes(np.zeros(2), coords)
    K = annular_sector_trig_stiffness(geometry, coords, material.D, thickness=1.0, quadrature_order=4)
    points, weights = unit_gauss(5)

    part_err = 0.0
    area = 0.0
    det_values = []
    for r in np.linspace(0.0, 1.0, 7):
        for s in np.linspace(0.0, 1.0, 7):
            part_err = max(
                part_err,
                abs(float(np.sum(annular_sector_trig_shape_functions(r, s, geometry.angle)) - 1.0)),
            )
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            _, detJ = annular_sector_trig_B_matrix(float(r), float(s), geometry, coords)
            area += wr * ws * detJ
            det_values.append(detJ)

    exact_area = 0.5 * (geometry.outer_radius**2 - geometry.inner_radius**2) * geometry.angle
    nodal_err = trig6_nodal_error(geometry.angle)
    u_patch = affine_displacement_2d(coords, TARGET_STRAIN).reshape(-1)
    patch_errors = []
    for r in points:
        for s in points:
            strain = annular_sector_trig_strain(float(r), float(s), geometry, coords, u_patch)
            patch_errors.append(relative_norm(strain - TARGET_STRAIN, TARGET_STRAIN))

    return {
        "case": "AS6",
        "partition_error": part_err,
        "nodal_error": nodal_err,
        "area_error": abs(area - exact_area) / exact_area,
        "min_detJ": float(min(det_values)),
        "translation_energy": max(
            normalized_energy(K, translation_mode_2d(coords, 0)),
            normalized_energy(K, translation_mode_2d(coords, 1)),
        ),
        "rotation_energy": normalized_energy(K, rotation_mode_2d(coords)),
        "patch_error": float(max(patch_errors)),
        "symmetry_error": relative_norm(K - K.T, K),
    }


def ds4_diagnostics(material: PlaneStressMaterial) -> dict[str, float | str]:
    mesh = disk_sector_trig_mesh(
        1.0,
        angular_divisions=1,
        theta_start=0.0,
        theta_end=ANGLE,
    )
    coords = mesh.nodes[mesh.elements[0]]
    geometry = DiskSectorTrigGeometry.from_nodes(np.zeros(2), coords)
    K = disk_sector_trig_stiffness(geometry, coords, material.D, thickness=1.0, quadrature_order=4)
    points, weights = unit_gauss(5)

    part_err = 0.0
    area = 0.0
    det_values = []
    for r in np.linspace(0.0, 1.0, 7):
        for s in np.linspace(0.0, 1.0, 7):
            part_err = max(
                part_err,
                abs(float(np.sum(disk_sector_trig_shape_functions(r, s, geometry.angle)) - 1.0)),
            )
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            _, detJ = disk_sector_trig_B_matrix(float(r), float(s), geometry, coords)
            area += wr * ws * detJ
            det_values.append(detJ)

    exact_area = disk_sector_trig_area(geometry)
    u_patch = affine_displacement_2d(coords, TARGET_STRAIN).reshape(-1)
    patch_errors = []
    for r in points:
        for s in points:
            strain = disk_sector_trig_strain(float(r), float(s), geometry, coords, u_patch)
            patch_errors.append(relative_norm(strain - TARGET_STRAIN, TARGET_STRAIN))

    return {
        "case": "DS4",
        "partition_error": part_err,
        "nodal_error": ds4_nodal_error(geometry.angle),
        "area_error": abs(area - exact_area) / exact_area,
        "min_detJ": float(min(det_values)),
        "translation_energy": max(
            normalized_energy(K, translation_mode_2d(coords, 0)),
            normalized_energy(K, translation_mode_2d(coords, 1)),
        ),
        "rotation_energy": normalized_energy(K, rotation_mode_2d(coords)),
        "patch_error": float(max(patch_errors)),
        "symmetry_error": relative_norm(K - K.T, K),
    }


def angular_ablation_rows() -> list[dict[str, float | str]]:
    s = np.linspace(0.0, 1.0, 801)
    theta_start = 0.0
    theta_nodes = theta_start + ANGLE * np.array([0.0, 0.5, 1.0])
    theta = theta_start + ANGLE * s
    exact = np.column_stack([np.cos(theta), np.sin(theta)])

    bases = [
        ("linear2", linear2_basis(s), theta_nodes[[0, 2]]),
        ("p2", p2_basis(s), theta_nodes),
        ("trig", trig_angular_shape_functions(s, ANGLE), theta_nodes),
    ]
    rows = []
    for name, basis, nodes in bases:
        approx = np.column_stack([basis @ np.cos(nodes), basis @ np.sin(nodes)])
        rows.append(
            {
                "basis": name,
                "nodes": basis.shape[1],
                "circle_error": float(np.max(np.linalg.norm(approx - exact, axis=1))),
                "partition_error": float(np.max(np.abs(np.sum(basis, axis=1) - 1.0))),
            }
        )
    return rows


def angular_space_consistency_rows(material: PlaneStressMaterial) -> list[dict[str, float | str]]:
    mesh = annular_sector_trig_mesh(
        0.5,
        1.0,
        radial_divisions=1,
        angular_divisions=1,
        theta_start=0.0,
        theta_end=ANGLE,
    )
    coords = mesh.nodes[mesh.elements[0]]
    trig_geometry = AnnularSectorTrigGeometry.from_nodes(np.zeros(2), coords)
    poly_geometry = AnnularSectorGeometry(
        center=trig_geometry.center,
        inner_radius=trig_geometry.inner_radius,
        outer_radius=trig_geometry.outer_radius,
        theta_start=trig_geometry.theta_start,
        theta_end=trig_geometry.theta_end,
    )
    return [
        polynomial_sector_consistency(poly_geometry, coords, material),
        trig_sector_consistency(trig_geometry, coords, material),
    ]


def polynomial_sector_consistency(
    geometry: AnnularSectorGeometry,
    coords: np.ndarray,
    material: PlaneStressMaterial,
) -> dict[str, float | str]:
    K = polynomial_annular_sector_stiffness(geometry, coords, material.D, quadrature_order=4)
    points, _ = unit_gauss(5)
    u_patch = affine_displacement_2d(coords, TARGET_STRAIN).reshape(-1)
    patch_errors = []
    for r in points:
        for s in points:
            strain = polynomial_annular_sector_strain(float(r), float(s), geometry, coords, u_patch)
            patch_errors.append(relative_norm(strain - TARGET_STRAIN, TARGET_STRAIN))
    return {
        "element": "poly-AS6",
        "boundary": "exact circular",
        "angular_basis": "$P_2(s)$",
        "coordinate_error": coordinate_reproduction_error(geometry, coords, basis="p2"),
        "rotation_energy": normalized_energy(K, rotation_mode_2d(coords)),
        "patch_error": float(max(patch_errors)),
    }


def trig_sector_consistency(
    geometry: AnnularSectorTrigGeometry,
    coords: np.ndarray,
    material: PlaneStressMaterial,
) -> dict[str, float | str]:
    K = annular_sector_trig_stiffness(geometry, coords, material.D, thickness=1.0, quadrature_order=4)
    points, _ = unit_gauss(5)
    u_patch = affine_displacement_2d(coords, TARGET_STRAIN).reshape(-1)
    patch_errors = []
    for r in points:
        for s in points:
            strain = annular_sector_trig_strain(float(r), float(s), geometry, coords, u_patch)
            patch_errors.append(relative_norm(strain - TARGET_STRAIN, TARGET_STRAIN))
    poly_geometry = AnnularSectorGeometry(
        center=geometry.center,
        inner_radius=geometry.inner_radius,
        outer_radius=geometry.outer_radius,
        theta_start=geometry.theta_start,
        theta_end=geometry.theta_end,
    )
    return {
        "element": "AS6",
        "boundary": "exact circular",
        "angular_basis": r"$\mathrm{span}\{1,\cos\theta,\sin\theta\}$",
        "coordinate_error": coordinate_reproduction_error(poly_geometry, coords, basis="trig"),
        "rotation_energy": normalized_energy(K, rotation_mode_2d(coords)),
        "patch_error": float(max(patch_errors)),
    }


def transition6_diagnostics(material: PlaneStressMaterial) -> dict[str, float | str]:
    coords = transition6_demo_coords()
    K = transition6_stiffness(coords, material.D, ANGLE)
    u_patch = affine_displacement_2d(coords, TARGET_STRAIN).reshape(-1)
    points, _ = unit_gauss(5)
    det_values = []
    patch_errors = []
    for xi in points:
        for s0, s1 in ((0.0, 0.5), (0.5, 1.0)):
            for shat in points:
                s = s0 + (s1 - s0) * shat
                B, detJ = transition6_B_matrix(coords, float(xi), float(s), ANGLE)
                strain = B @ u_patch
                det_values.append(detJ)
                patch_errors.append(relative_norm(strain - TARGET_STRAIN, TARGET_STRAIN))

    return {
        "case": "C6",
        "partition_error": transition6_partition_error(),
        "nodal_error": transition6_nodal_error(),
        "min_detJ": float(min(det_values)),
        "translation_energy": max(
            normalized_energy(K, translation_mode_2d(coords, 0)),
            normalized_energy(K, translation_mode_2d(coords, 1)),
        ),
        "rotation_energy": normalized_energy(K, rotation_mode_2d(coords)),
        "transition_patch_error": float(max(patch_errors)),
        "mixed_patch_error": mixed_patch_error_2d(material),
    }


def c5_diagnostics(material: PlaneStressMaterial) -> dict[str, float | str]:
    coords = c5_demo_coords()
    K = transition5_stiffness(coords, material.D, ANGLE)
    u_patch = affine_displacement_2d(coords, TARGET_STRAIN).reshape(-1)
    points, _ = unit_gauss(5)
    det_values = []
    patch_errors = []
    for xi in points:
        for s in points:
            B, detJ = transition5_B_matrix(coords, float(xi), float(s), ANGLE)
            strain = B @ u_patch
            det_values.append(detJ)
            patch_errors.append(relative_norm(strain - TARGET_STRAIN, TARGET_STRAIN))

    return {
        "cell": "C5",
        "q4_side": "linear",
        "nodes": 5,
        "partition_error": c5_partition_error(),
        "nodal_error": c5_nodal_error(),
        "min_detJ": float(min(det_values)),
        "rotation_energy": normalized_energy(K, rotation_mode_2d(coords)),
        "patch_error": float(max(patch_errors)),
    }


def c6_single_cell_diagnostics(material: PlaneStressMaterial) -> dict[str, float | str]:
    row = transition6_diagnostics(material)
    return {
        "cell": "C6",
        "q4_side": "split-linear",
        "nodes": 6,
        "partition_error": row["partition_error"],
        "nodal_error": row["nodal_error"],
        "min_detJ": row["min_detJ"],
        "rotation_energy": row["rotation_energy"],
        "patch_error": row["transition_patch_error"],
    }


def transition6_shape_functions(xi: float, s: float, angle: float) -> np.ndarray:
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    lam = split_linear_basis(s)
    return np.array(
        [
            (1.0 - xi) * psi[0],
            (1.0 - xi) * psi[1],
            (1.0 - xi) * psi[2],
            xi * lam[0],
            xi * lam[1],
            xi * lam[2],
        ],
        dtype=float,
    )


def transition6_shape_gradients(xi: float, s: float, angle: float) -> np.ndarray:
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(float(s), angle)
    lam = split_linear_basis(s)
    dlam = split_linear_basis_derivatives(s)
    return np.array(
        [
            [-psi[0], -psi[1], -psi[2], lam[0], lam[1], lam[2]],
            [
                (1.0 - xi) * dpsi[0],
                (1.0 - xi) * dpsi[1],
                (1.0 - xi) * dpsi[2],
                xi * dlam[0],
                xi * dlam[1],
                xi * dlam[2],
            ],
        ],
        dtype=float,
    )


def transition6_B_matrix(coords: np.ndarray, xi: float, s: float, angle: float) -> tuple[np.ndarray, float]:
    dN_dnatural = transition6_shape_gradients(xi, s, angle)
    J = np.asarray(coords, dtype=float).T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("transition6 mapping has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    B = np.zeros((3, 12), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def transition6_stiffness(coords: np.ndarray, D: np.ndarray, angle: float) -> np.ndarray:
    points, weights = unit_gauss(4)
    K = np.zeros((12, 12), dtype=float)
    for xi, wx in zip(points, weights):
        for s0, s1 in ((0.0, 0.5), (0.5, 1.0)):
            for shat, ws in zip(points, weights):
                s = s0 + (s1 - s0) * shat
                B, detJ = transition6_B_matrix(coords, float(xi), float(s), angle)
                K += wx * ws * (s1 - s0) * detJ * (B.T @ D @ B)
    return K


def transition6_strain(coords: np.ndarray, element_u: np.ndarray, xi: float, s: float, angle: float) -> np.ndarray:
    B, _ = transition6_B_matrix(coords, xi, s, angle)
    return B @ np.asarray(element_u, dtype=float).reshape(12)


def transition6_demo_coords() -> np.ndarray:
    trig = np.array(
        [
            [1.0, 0.0],
            [np.sqrt(0.5), np.sqrt(0.5)],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    linear = np.array(
        [
            [1.65, 0.0],
            [1.65, 1.65],
            [0.0, 1.65],
        ],
        dtype=float,
    )
    return np.vstack([trig, linear])


def c5_demo_coords() -> np.ndarray:
    trig = np.array(
        [
            [1.0, 0.0],
            [np.sqrt(0.5), np.sqrt(0.5)],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    linear = np.array(
        [
            [1.65, 0.0],
            [0.0, 1.65],
        ],
        dtype=float,
    )
    return np.vstack([trig, linear])


def q4_transition_patch_coords() -> list[np.ndarray]:
    shared = transition6_demo_coords()[3:6]
    outer_right_0 = np.array([2.20, 0.0])
    outer_right_1 = np.array([2.20, 1.65])
    outer_top_0 = np.array([1.65, 2.20])
    outer_top_1 = np.array([0.0, 2.20])
    lower = np.array(
        [
            shared[0],
            outer_right_0,
            outer_right_1,
            shared[1],
        ],
        dtype=float,
    )
    upper = np.array(
        [
            shared[1],
            outer_top_0,
            outer_top_1,
            shared[2],
        ],
        dtype=float,
    )
    return [lower, upper]


def trig6_nodal_error(angle: float) -> float:
    points = [(0.0, 0.0), (1.0, 0.0), (0.0, 0.5), (1.0, 0.5), (0.0, 1.0), (1.0, 1.0)]
    values = []
    for node_id, natural in enumerate(points):
        expected = np.zeros(6)
        expected[node_id] = 1.0
        values.append(float(np.max(np.abs(annular_sector_trig_shape_functions(*natural, angle) - expected))))
    return float(max(values))


def ds4_nodal_error(angle: float) -> float:
    points = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0)]
    values = []
    for node_id, natural in enumerate(points):
        expected = np.zeros(4)
        expected[node_id] = 1.0
        values.append(float(np.max(np.abs(disk_sector_trig_shape_functions(*natural, angle) - expected))))
    return float(max(values))


def transition6_partition_error() -> float:
    values = []
    for xi in np.linspace(0.0, 1.0, 7):
        for s in np.linspace(0.0, 1.0, 7):
            values.append(abs(float(np.sum(transition6_shape_functions(xi, s, ANGLE)) - 1.0)))
    return float(max(values))


def transition6_nodal_error() -> float:
    points = [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0)]
    values = []
    for node_id, natural in enumerate(points):
        expected = np.zeros(6)
        expected[node_id] = 1.0
        values.append(float(np.max(np.abs(transition6_shape_functions(*natural, ANGLE) - expected))))
    return float(max(values))


def c5_partition_error() -> float:
    values = []
    for xi in np.linspace(0.0, 1.0, 7):
        for s in np.linspace(0.0, 1.0, 7):
            values.append(abs(float(np.sum(transition5_shape_functions(xi, s, ANGLE)) - 1.0)))
    return float(max(values))


def c5_nodal_error() -> float:
    points = [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    values = []
    for node_id, natural in enumerate(points):
        expected = np.zeros(5)
        expected[node_id] = 1.0
        values.append(float(np.max(np.abs(transition5_shape_functions(*natural, ANGLE) - expected))))
    return float(max(values))


def mixed_patch_error_2d(material: PlaneStressMaterial) -> float:
    trig_mesh = annular_sector_trig_mesh(
        0.5,
        1.0,
        radial_divisions=1,
        angular_divisions=1,
        theta_start=0.0,
        theta_end=ANGLE,
    )
    trig_coords = trig_mesh.nodes[trig_mesh.elements[0]]
    trig_geometry = AnnularSectorTrigGeometry.from_nodes(np.zeros(2), trig_coords)
    trig_u = affine_displacement_2d(trig_coords, TARGET_STRAIN)
    trig_strain = annular_sector_trig_strain(0.41, 0.37, trig_geometry, trig_coords, trig_u.reshape(-1))

    trans_coords = transition6_demo_coords()
    trans_u = affine_displacement_2d(trans_coords, TARGET_STRAIN)
    trans_strain = transition6_strain(trans_coords, trans_u.reshape(-1), 0.43, 0.61, ANGLE)

    q4_errors = []
    for q4_coords in q4_transition_patch_coords():
        q4_u = affine_displacement_2d(q4_coords, TARGET_STRAIN)
        q4_strain_value = q4_strain(q4_coords, q4_u.reshape(-1), 0.17, -0.23)
        q4_errors.append(np.linalg.norm(q4_strain_value - TARGET_STRAIN))
        # Also assemble once to exercise the standard Q4 stiffness path used in the mixed patch.
        _ = q4_stiffness(q4_coords, material.D)

    errors = [
        np.linalg.norm(trig_strain - TARGET_STRAIN),
        np.linalg.norm(trans_strain - TARGET_STRAIN),
        max(q4_errors),
    ]
    return float(max(errors) / np.linalg.norm(TARGET_STRAIN))


def split_linear_basis(s: float) -> np.ndarray:
    if s <= 0.5:
        return np.array([1.0 - 2.0 * s, 2.0 * s, 0.0], dtype=float)
    return np.array([0.0, 2.0 * (1.0 - s), 2.0 * s - 1.0], dtype=float)


def split_linear_basis_derivatives(s: float) -> np.ndarray:
    if s <= 0.5:
        return np.array([-2.0, 2.0, 0.0], dtype=float)
    return np.array([0.0, -2.0, 2.0], dtype=float)


def affine_displacement_2d(nodes: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, gxy = strain
    xy = np.asarray(nodes, dtype=float)
    x, y = xy[:, 0], xy[:, 1]
    u = np.zeros_like(xy)
    u[:, 0] = exx * x + 0.5 * gxy * y
    u[:, 1] = eyy * y + 0.5 * gxy * x
    return u


def translation_mode_2d(nodes: np.ndarray, axis: int) -> np.ndarray:
    u = np.zeros_like(np.asarray(nodes, dtype=float))
    u[:, axis] = 1.0
    return u.reshape(-1)


def rotation_mode_2d(nodes: np.ndarray) -> np.ndarray:
    xy = np.asarray(nodes, dtype=float)
    u = np.zeros_like(xy)
    u[:, 0] = -xy[:, 1]
    u[:, 1] = xy[:, 0]
    return u.reshape(-1)


def linear2_basis(s: np.ndarray) -> np.ndarray:
    return np.column_stack([1.0 - s, s])


def p2_basis(s: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            2.0 * (s - 0.5) * (s - 1.0),
            4.0 * s * (1.0 - s),
            2.0 * s * (s - 0.5),
        ]
    )


def p2_basis_values(s: float) -> np.ndarray:
    ss = float(s)
    return np.array(
        [
            2.0 * (ss - 0.5) * (ss - 1.0),
            4.0 * ss * (1.0 - ss),
            2.0 * ss * (ss - 0.5),
        ],
        dtype=float,
    )


def p2_basis_derivatives(s: float) -> np.ndarray:
    ss = float(s)
    return np.array([4.0 * ss - 3.0, 4.0 - 8.0 * ss, 4.0 * ss - 1.0], dtype=float)


def polynomial_annular_sector_shape_functions(r: float, s: float) -> np.ndarray:
    rr = float(r)
    p = p2_basis_values(s)
    return np.array(
        [
            (1.0 - rr) * p[0],
            rr * p[0],
            (1.0 - rr) * p[1],
            rr * p[1],
            (1.0 - rr) * p[2],
            rr * p[2],
        ],
        dtype=float,
    )


def polynomial_annular_sector_shape_gradients(r: float, s: float) -> np.ndarray:
    rr = float(r)
    p = p2_basis_values(s)
    dp = p2_basis_derivatives(s)
    return np.array(
        [
            [-p[0], p[0], -p[1], p[1], -p[2], p[2]],
            [
                (1.0 - rr) * dp[0],
                rr * dp[0],
                (1.0 - rr) * dp[1],
                rr * dp[1],
                (1.0 - rr) * dp[2],
                rr * dp[2],
            ],
        ],
        dtype=float,
    )


def polynomial_annular_sector_B_matrix(
    r: float,
    s: float,
    geometry: AnnularSectorGeometry,
) -> tuple[np.ndarray, float]:
    J, detJ = annular_sector_jacobian_matrix(float(r), float(s), geometry)
    dN_dnatural = polynomial_annular_sector_shape_gradients(float(r), float(s))
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((3, 12), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def polynomial_annular_sector_stiffness(
    geometry: AnnularSectorGeometry,
    coords: np.ndarray,
    D: np.ndarray,
    thickness: float = 1.0,
    quadrature_order: int = 4,
) -> np.ndarray:
    _ = coords
    points, weights = unit_gauss(quadrature_order)
    K = np.zeros((12, 12), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            B, detJ = polynomial_annular_sector_B_matrix(float(r), float(s), geometry)
            K += thickness * wr * ws * detJ * (B.T @ D @ B)
    return K


def polynomial_annular_sector_strain(
    r: float,
    s: float,
    geometry: AnnularSectorGeometry,
    coords: np.ndarray,
    element_u: np.ndarray,
) -> np.ndarray:
    _ = coords
    B, _ = polynomial_annular_sector_B_matrix(float(r), float(s), geometry)
    return B @ np.asarray(element_u, dtype=float).reshape(12)


def coordinate_reproduction_error(
    geometry: AnnularSectorGeometry,
    coords: np.ndarray,
    *,
    basis: str,
) -> float:
    errors = []
    for r in np.linspace(0.0, 1.0, 41):
        for s in np.linspace(0.0, 1.0, 81):
            exact = annular_sector_physical_coordinates(float(r), float(s), geometry)
            if basis == "p2":
                N = polynomial_annular_sector_shape_functions(float(r), float(s))
            elif basis == "trig":
                N = annular_sector_trig_shape_functions(float(r), float(s), geometry.angle)
            else:
                raise ValueError(f"unknown basis {basis}")
            approx = N @ coords
            errors.append(float(np.linalg.norm(approx - exact)))
    scale = max(1.0, geometry.outer_radius)
    return float(max(errors) / scale)


def normalized_energy(K: np.ndarray, d: np.ndarray) -> float:
    numerator = abs(float(d @ (K @ d)))
    eigmax = float(np.max(np.abs(np.linalg.eigvalsh(K))))
    denominator = eigmax * float(d @ d)
    return numerator / denominator


def relative_norm(value: np.ndarray, reference: np.ndarray) -> float:
    denom = float(np.linalg.norm(reference))
    if denom == 0.0:
        return float(np.linalg.norm(value))
    return float(np.linalg.norm(value) / denom)


def unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_trig6_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l r r r r r r r}",
        r"\hline",
        (
            r"Case & part. err. & nodal err. & area err. & $\min J_q$ & $\widehat{E}_{trans}$ & "
            r"$\widehat{E}_{rot}$ & $e_{patch}$ \\"
        ),
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['case']} & {sci(float(row['partition_error']))} & "
            f"{sci(float(row['nodal_error']))} & {sci(float(row['area_error']))} & "
            f"{sci(float(row['min_detJ']))} & "
            f"{sci(float(row['translation_energy']))} & {sci(float(row['rotation_energy']))} & "
            f"{sci(float(row['patch_error']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def write_ablation_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l r r r}",
        r"\hline",
        r"Angular basis & nodes & $e_{circ}$ & part. err. \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['basis']} & {int(row['nodes'])} & "
            f"{sci(float(row['circle_error']))} & {sci(float(row['partition_error']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def write_angular_space_consistency_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l l l r r r}",
        r"\hline",
        (
            r"Element variant & Boundary & Angular basis & $e_{coord}$ & "
            r"$\widehat{E}_{rot}$ & $e_{patch}$ \\"
        ),
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['element']} & {row['boundary']} & {row['angular_basis']} & "
            f"{sci(float(row['coordinate_error']))} & "
            f"{sci(float(row['rotation_energy']))} & "
            f"{sci(float(row['patch_error']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def write_transition_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l r r r r r r}",
        r"\hline",
        (
            r"Case & part. err. & nodal err. & $\min J$ & $\widehat{E}_{rot}$ & "
            r"$e_{patch}^{C6}$ & $e_{patch}^{mix}$ \\"
        ),
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['case']} & {sci(float(row['partition_error']))} & "
            f"{sci(float(row['nodal_error']))} & {sci(float(row['min_detJ']))} & "
            f"{sci(float(row['rotation_energy']))} & "
            f"{sci(float(row['transition_patch_error']))} & {sci(float(row['mixed_patch_error']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def write_c5_c6_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l l r r r r r r}",
        r"\hline",
        (
            r"Cell & Q4 side & nodes & part. err. & nodal err. & $\min J$ & "
            r"$\widehat{E}_{rot}$ & $e_{patch}$ \\"
        ),
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['cell']} & {row['q4_side']} & {int(row['nodes'])} & "
            f"{sci(float(row['partition_error']))} & {sci(float(row['nodal_error']))} & "
            f"{sci(float(row['min_detJ']))} & {sci(float(row['rotation_energy']))} & "
            f"{sci(float(row['patch_error']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def sci(value: float) -> str:
    if value == 0.0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / 10.0**exponent
    return rf"${mantissa:.3f}\times10^{{{exponent}}}$"


if __name__ == "__main__":
    main()
