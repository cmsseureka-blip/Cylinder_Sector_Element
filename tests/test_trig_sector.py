from __future__ import annotations

import unittest

import numpy as np

from plate_element import (
    SolidMaterial,
    annular_sector_trig_mesh,
    annular_sector_trig18_solid_mesh,
    annular_sector_trig18_solid_shape_functions,
    annular_sector_trig_shape_functions,
    annular_sector_trig_solid_mesh,
    annular_sector_trig_solid_shape_functions,
    assemble_stiffness,
    element_results,
    homothetic_elliptic_sector_trig_solid_jacobian_matrix,
    homothetic_elliptic_sector_trig_solid_mesh,
    homothetic_elliptic_sector_trig_solid_physical_coordinates,
    inner_elliptic_pressure_load,
    transition10_B_matrix,
    transition10_shape_functions,
    transition10_stiffness,
    transition10_strain,
)
from plate_element.hexahedron import h8_strain
from plate_element.sector import trig_angular_shape_functions


class TrigSectorElementTests(unittest.TestCase):
    def test_2d_shape_functions_match_product_nodes(self) -> None:
        angle = 0.5 * np.pi
        cases = [
            (0.0, 0.0, [1, 0, 0, 0, 0, 0]),
            (1.0, 0.0, [0, 1, 0, 0, 0, 0]),
            (0.0, 0.5, [0, 0, 1, 0, 0, 0]),
            (1.0, 0.5, [0, 0, 0, 1, 0, 0]),
            (0.0, 1.0, [0, 0, 0, 0, 1, 0]),
            (1.0, 1.0, [0, 0, 0, 0, 0, 1]),
        ]
        for r, s, expected in cases:
            np.testing.assert_allclose(
                annular_sector_trig_shape_functions(r, s, angle),
                expected,
                atol=1e-14,
            )
        self.assertAlmostEqual(
            float(np.sum(annular_sector_trig_shape_functions(0.37, 0.61, angle))),
            1.0,
        )

    def test_3d_shape_functions_match_product_nodes(self) -> None:
        angle = 0.5 * np.pi
        points = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.5, 0.0),
            (1.0, 0.5, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (0.0, 0.5, 1.0),
            (1.0, 0.5, 1.0),
            (0.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
        ]
        for local, point in enumerate(points):
            expected = np.zeros(12)
            expected[local] = 1.0
            np.testing.assert_allclose(
                annular_sector_trig_solid_shape_functions(*point, angle),
                expected,
                atol=1e-14,
            )
        self.assertAlmostEqual(
            float(np.sum(annular_sector_trig_solid_shape_functions(0.37, 0.61, 0.29, angle))),
            1.0,
        )

    def test_trig18_shape_functions_match_product_nodes(self) -> None:
        angle = 0.5 * np.pi
        points = []
        for t in (0.0, 1.0):
            for s in (0.0, 0.5, 1.0):
                for r in (0.0, 0.5, 1.0):
                    points.append((r, s, t))
        for local, point in enumerate(points):
            expected = np.zeros(18)
            expected[local] = 1.0
            np.testing.assert_allclose(
                annular_sector_trig18_solid_shape_functions(*point, angle),
                expected,
                atol=1e-14,
            )
        self.assertAlmostEqual(
            float(np.sum(annular_sector_trig18_solid_shape_functions(0.37, 0.61, 0.29, angle))),
            1.0,
        )

    def test_trig_basis_reproduces_circle_for_small_sector_angle(self) -> None:
        angle = np.pi / 1024.0
        theta_start = 0.37
        s = np.linspace(0.0, 1.0, 21)
        psi = trig_angular_shape_functions(s, angle)
        theta_nodes = theta_start + angle * np.array([0.0, 0.5, 1.0])
        theta = theta_start + angle * s
        np.testing.assert_allclose(np.sum(psi, axis=1), 1.0, atol=1e-13)
        np.testing.assert_allclose(psi @ np.cos(theta_nodes), np.cos(theta), atol=1e-13)
        np.testing.assert_allclose(psi @ np.sin(theta_nodes), np.sin(theta), atol=1e-13)

    def test_mesh_assembles_and_has_expected_element_type(self) -> None:
        mesh2 = annular_sector_trig_mesh(0.5, 1.0, radial_divisions=2, angular_divisions=3)
        self.assertEqual(mesh2.element_type, "ANNULAR_SECTOR_TRIG")
        self.assertEqual(mesh2.elements.shape[1], 6)

        mesh3 = annular_sector_trig_solid_mesh(
            0.5,
            1.0,
            0.25,
            radial_divisions=2,
            angular_divisions=3,
            axial_divisions=1,
        )
        self.assertEqual(mesh3.element_type, "ANNULAR_SECTOR_TRIG_SOLID")
        self.assertEqual(mesh3.elements.shape[1], 12)
        material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.3)
        K = assemble_stiffness(mesh3, material.D)
        self.assertEqual(K.shape, (mesh3.dofs_per_node * len(mesh3.nodes),) * 2)

        mesh18 = annular_sector_trig18_solid_mesh(
            0.5,
            1.0,
            0.25,
            radial_divisions=2,
            angular_divisions=3,
            axial_divisions=1,
        )
        self.assertEqual(mesh18.element_type, "ANNULAR_SECTOR_TRIG18_SOLID")
        self.assertEqual(mesh18.elements.shape[1], 18)
        K18 = assemble_stiffness(mesh18, material.D)
        self.assertEqual(K18.shape, (mesh18.dofs_per_node * len(mesh18.nodes),) * 2)

    def test_single_element_recovers_rigid_rotation_and_constant_strain(self) -> None:
        mesh = annular_sector_trig_solid_mesh(
            0.5,
            1.0,
            0.25,
            radial_divisions=1,
            angular_divisions=1,
            axial_divisions=1,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.3)
        K = assemble_stiffness(mesh, material.D).toarray()
        xyz = mesh.nodes
        rotation = np.zeros_like(xyz)
        rotation[:, 0] = -xyz[:, 1]
        rotation[:, 1] = xyz[:, 0]
        energy = abs(float(rotation.reshape(-1) @ (K @ rotation.reshape(-1))))
        scale = float(np.max(np.abs(np.linalg.eigvalsh(K))) * rotation.reshape(-1) @ rotation.reshape(-1))
        self.assertLess(energy / scale, 1e-12)

        strain = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])
        u = np.zeros_like(xyz)
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        u[:, 0] = strain[0] * x + 0.5 * strain[3] * y + 0.5 * strain[5] * z
        u[:, 1] = strain[1] * y + 0.5 * strain[3] * x + 0.5 * strain[4] * z
        u[:, 2] = strain[2] * z + 0.5 * strain[4] * y + 0.5 * strain[5] * x
        result = element_results(mesh, u.reshape(-1), material.D)["strain"][0]
        np.testing.assert_allclose(result, strain, atol=1e-14)

    def test_trig18_single_element_recovers_rigid_rotation_and_constant_strain(self) -> None:
        mesh = annular_sector_trig18_solid_mesh(
            0.5,
            1.0,
            0.25,
            radial_divisions=1,
            angular_divisions=1,
            axial_divisions=1,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.3)
        K = assemble_stiffness(mesh, material.D).toarray()
        xyz = mesh.nodes
        rotation = np.zeros_like(xyz)
        rotation[:, 0] = -xyz[:, 1]
        rotation[:, 1] = xyz[:, 0]
        energy = abs(float(rotation.reshape(-1) @ (K @ rotation.reshape(-1))))
        scale = float(np.max(np.abs(np.linalg.eigvalsh(K))) * rotation.reshape(-1) @ rotation.reshape(-1))
        self.assertLess(energy / scale, 1e-12)

        strain = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])
        u = constant_strain_displacement(xyz, strain)
        result = element_results(mesh, u.reshape(-1), material.D)["strain"][0]
        np.testing.assert_allclose(result, strain, atol=2e-14)

    def test_elliptic_sector_reproduces_geometry_and_patch_modes(self) -> None:
        mesh = homothetic_elliptic_sector_trig_solid_mesh(
            0.5,
            0.35,
            1.0,
            0.70,
            0.25,
            radial_divisions=1,
            angular_divisions=1,
            axial_divisions=1,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        self.assertEqual(mesh.element_type, "HOMOTHETIC_ELLIPTIC_SECTOR_TRIG_SOLID")
        material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.3)
        K = assemble_stiffness(mesh, material.D).toarray()
        geometry = mesh_elliptic_geometry(mesh, 0)
        coords = mesh.nodes[mesh.elements[0]]
        for r, s, t in [(0.21, 0.37, 0.66), (0.72, 0.54, 0.18)]:
            N = annular_sector_trig_solid_shape_functions(r, s, t, geometry.angle)
            np.testing.assert_allclose(
                N @ coords,
                homothetic_elliptic_sector_trig_solid_physical_coordinates(r, s, t, geometry),
                atol=1e-14,
            )
            _, detJ = homothetic_elliptic_sector_trig_solid_jacobian_matrix(r, s, t, geometry)
            self.assertGreater(detJ, 0.0)

        xyz = mesh.nodes
        rotation = np.zeros_like(xyz)
        rotation[:, 0] = -xyz[:, 1]
        rotation[:, 1] = xyz[:, 0]
        energy = abs(float(rotation.reshape(-1) @ (K @ rotation.reshape(-1))))
        scale = float(np.max(np.abs(np.linalg.eigvalsh(K))) * rotation.reshape(-1) @ rotation.reshape(-1))
        self.assertLess(energy / scale, 1e-12)

        strain = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])
        u = np.zeros_like(xyz)
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        u[:, 0] = strain[0] * x + 0.5 * strain[3] * y + 0.5 * strain[5] * z
        u[:, 1] = strain[1] * y + 0.5 * strain[3] * x + 0.5 * strain[4] * z
        u[:, 2] = strain[2] * z + 0.5 * strain[4] * y + 0.5 * strain[5] * x
        result = element_results(mesh, u.reshape(-1), material.D)["strain"][0]
        np.testing.assert_allclose(result, strain, atol=1e-14)

    def test_elliptic_pressure_resultant_matches_exact_quarter_ellipse(self) -> None:
        mesh = homothetic_elliptic_sector_trig_solid_mesh(
            0.5,
            0.35,
            1.0,
            0.70,
            0.25,
            radial_divisions=1,
            angular_divisions=1,
            axial_divisions=1,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        pressure = 5.0e6
        loads = inner_elliptic_pressure_load(mesh, pressure, quadrature_order=8)
        resultant = loads.reshape((-1, 3)).sum(axis=0)
        expected = np.array([pressure * 0.35 * 0.25, pressure * 0.5 * 0.25, 0.0])
        np.testing.assert_allclose(resultant, expected, rtol=1e-13, atol=1e-8)

    def test_transition10_shape_functions_and_affine_patch(self) -> None:
        angle = 0.5 * np.pi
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
        for node_id, natural in enumerate(natural_nodes):
            expected = np.zeros(10)
            expected[node_id] = 1.0
            np.testing.assert_allclose(
                transition10_shape_functions(*natural, angle),
                expected,
                atol=1e-14,
            )
        self.assertAlmostEqual(
            float(np.sum(transition10_shape_functions(0.34, 0.57, 0.41, angle))),
            1.0,
        )

        coords = transition10_demo_coords()
        B, detJ = transition10_B_matrix(coords, 0.35, 0.45, 0.55, angle)
        self.assertEqual(B.shape, (6, 30))
        self.assertGreater(detJ, 0.0)
        material = SolidMaterial(young_modulus=1000.0, poisson_ratio=0.25)
        K = transition10_stiffness(coords, material.D, angle)
        self.assertEqual(K.shape, (30, 30))
        np.testing.assert_allclose(K, K.T, atol=1e-10)

        strain = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])
        u = constant_strain_displacement(coords, strain)
        recovered = transition10_strain(coords, u.reshape(-1), angle, 0.35, 0.45, 0.55)
        np.testing.assert_allclose(recovered, strain, atol=2e-14)

    def test_trig_transition_h8_patch_strains_are_consistent(self) -> None:
        strain = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])
        trig_coords, trans_coords, h8_coords = mixed_transition_patch_coords()
        trig_mesh = annular_sector_trig_solid_mesh(
            0.5,
            1.0,
            0.25,
            radial_divisions=1,
            angular_divisions=1,
            axial_divisions=1,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        trig_u = constant_strain_displacement(trig_mesh.nodes, strain)
        trans_u = constant_strain_displacement(trans_coords, strain)
        h8_u = constant_strain_displacement(h8_coords, strain)

        material = SolidMaterial(young_modulus=1000.0, poisson_ratio=0.25)
        trig_result = element_results(trig_mesh, trig_u.reshape(-1), material.D)["strain"][0]
        trans_result = transition10_strain(
            trans_coords,
            trans_u.reshape(-1),
            0.5 * np.pi,
            0.37,
            0.43,
            0.61,
        )
        h8_result = h8_strain(h8_coords, h8_u.reshape(-1), 0.1, -0.2, 0.3)
        np.testing.assert_allclose(trig_result, strain, atol=2e-14)
        np.testing.assert_allclose(trans_result, strain, atol=2e-14)
        np.testing.assert_allclose(h8_result, strain, atol=2e-14)


def mesh_elliptic_geometry(mesh, element_index):
    from plate_element import HomotheticEllipticSectorTrigSolidGeometry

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


def mixed_transition_patch_coords() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trig_mesh = annular_sector_trig_solid_mesh(
        0.5,
        1.0,
        0.25,
        radial_divisions=1,
        angular_divisions=1,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    trig_coords = trig_mesh.nodes[trig_mesh.elements[0]]
    trans_coords = transition10_demo_coords()
    h8_coords = np.array(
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
    return trig_coords, trans_coords, h8_coords


def constant_strain_displacement(nodes: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, ezz, gxy, gyz, gzx = strain
    xyz = np.asarray(nodes, dtype=float)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    u = np.zeros_like(xyz)
    u[:, 0] = exx * x + 0.5 * gxy * y + 0.5 * gzx * z
    u[:, 1] = eyy * y + 0.5 * gxy * x + 0.5 * gyz * z
    u[:, 2] = ezz * z + 0.5 * gyz * y + 0.5 * gzx * x
    return u


if __name__ == "__main__":
    unittest.main()
