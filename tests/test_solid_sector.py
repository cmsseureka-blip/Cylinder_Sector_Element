from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorSolidGeometry,
    SectorSolidGeometry,
    SolidMaterial,
    annular_sector_solid_mesh,
    assemble_stiffness,
    cylindrical_sector_solid_mesh,
    solve_dirichlet,
)
from plate_element.solid import (
    annular_sector_solid_B_matrix,
    annular_sector_solid_jacobian_matrix,
    annular_sector_solid_physical_coordinates,
    annular_sector_solid_shape_functions,
    annular_sector_solid_stiffness,
    annular_sector_solid_strain,
    annular_sector_solid_volume,
    sector_solid_B_matrix,
    sector_solid_jacobian_matrix,
    sector_solid_physical_coordinates,
    sector_solid_shape_functions,
    sector_solid_stiffness,
    sector_solid_strain,
    sector_solid_volume,
)


class SectorSolidTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = SectorSolidGeometry(
            center=(0.25, -0.5),
            radius=1.6,
            theta_start=0.2,
            theta_end=1.4,
            z_bottom=-0.3,
            z_top=0.8,
        )
        self.material = SolidMaterial(young_modulus=1000.0, poisson_ratio=0.25)

    def test_shape_functions_match_nodes_and_sum_to_one(self) -> None:
        natural_nodes = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
        ]
        for i, natural in enumerate(natural_nodes):
            expected = np.zeros(6)
            expected[i] = 1.0
            np.testing.assert_allclose(sector_solid_shape_functions(*natural), expected)

        rho = np.linspace(0.0, 1.0, 5)
        eta = np.linspace(0.0, 1.0, 6)
        zeta = np.linspace(0.0, 1.0, 7)
        Rho, Eta, Zeta = np.meshgrid(rho, eta, zeta, indexing="ij")
        N = sector_solid_shape_functions(Rho, Eta, Zeta)
        np.testing.assert_allclose(N.sum(axis=-1), 1.0, atol=1e-14)

    def test_physical_coordinates_match_nodes(self) -> None:
        natural_nodes = [
            (0.0, 0.0, 0.0, 0.0, self.geometry.theta_start),
            (1.0, 0.0, 0.0, self.geometry.radius, self.geometry.theta_start),
            (1.0, 1.0, 0.0, self.geometry.radius, self.geometry.theta_end),
            (0.0, 0.0, 1.0, 0.0, self.geometry.theta_start),
            (1.0, 0.0, 1.0, self.geometry.radius, self.geometry.theta_start),
            (1.0, 1.0, 1.0, self.geometry.radius, self.geometry.theta_end),
        ]
        for rho, eta, zeta, radius, theta in natural_nodes:
            z = self.geometry.z_bottom + zeta * self.geometry.height
            expected = np.array(
                [
                    self.geometry.center[0] + radius * np.cos(theta),
                    self.geometry.center[1] + radius * np.sin(theta),
                    z,
                ]
            )
            actual = sector_solid_physical_coordinates(rho, eta, zeta, self.geometry)
            np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_integrated_jacobian_matches_volume(self) -> None:
        points, weights = leggauss(4)
        points = 0.5 * (points + 1.0)
        weights = 0.5 * weights
        volume = 0.0
        for rho, wr in zip(points, weights):
            for eta, wt in zip(points, weights):
                for zeta, wz in zip(points, weights):
                    _, detJ = sector_solid_jacobian_matrix(
                        float(rho), float(eta), float(zeta), self.geometry
                    )
                    volume += wr * wt * wz * detJ
        self.assertAlmostEqual(volume, sector_solid_volume(self.geometry), places=13)

    def test_translation_and_axial_strain(self) -> None:
        translation = np.tile(np.array([3.0, -2.0, 5.0]), 6)
        strain = sector_solid_strain(0.37, 0.61, 0.29, self.geometry, translation)
        np.testing.assert_allclose(strain, np.zeros(6), atol=1e-13)

        nodes = []
        for natural in [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
        ]:
            nodes.append(sector_solid_physical_coordinates(*natural, self.geometry))
        nodes = np.asarray(nodes)
        alpha = 0.004
        element_u = np.zeros(18)
        element_u[2::3] = alpha * nodes[:, 2]
        strain = sector_solid_strain(0.37, 0.61, 0.29, self.geometry, element_u)
        np.testing.assert_allclose(strain, [0.0, 0.0, alpha, 0.0, 0.0, 0.0], atol=1e-13)

    def test_B_and_stiffness_shapes(self) -> None:
        B, detJ = sector_solid_B_matrix(0.5, 0.5, 0.5, self.geometry)
        self.assertEqual(B.shape, (6, 18))
        self.assertGreater(detJ, 0.0)

        ke = sector_solid_stiffness(self.geometry, self.material.D)
        self.assertEqual(ke.shape, (18, 18))
        np.testing.assert_allclose(ke, ke.T, atol=1e-11)

    def test_cylindrical_sector_solid_mesh_smoke(self) -> None:
        mesh = cylindrical_sector_solid_mesh(
            radius=1.0,
            height=0.2,
            angular_divisions=4,
            axial_divisions=2,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        self.assertEqual(mesh.element_type, "SECTOR_SOLID")
        self.assertEqual(mesh.dofs_per_node, 3)
        self.assertEqual(mesh.nodes.shape, (18, 3))
        self.assertEqual(mesh.elements.shape, (8, 6))

        K = assemble_stiffness(mesh, self.material.D)
        self.assertEqual(K.shape, (54, 54))
        self.assertGreater(K.nnz, 0)


class AnnularSectorSolidTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = AnnularSectorSolidGeometry(
            center=(0.25, -0.5),
            inner_radius=0.7,
            outer_radius=2.0,
            theta_start=0.2,
            theta_end=1.4,
            z_bottom=-0.3,
            z_top=0.8,
        )
        self.material = SolidMaterial(young_modulus=1000.0, poisson_ratio=0.25)

    def test_shape_functions_match_nodes_and_sum_to_one(self) -> None:
        natural_nodes = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        ]
        for i, natural in enumerate(natural_nodes):
            expected = np.zeros(8)
            expected[i] = 1.0
            np.testing.assert_allclose(
                annular_sector_solid_shape_functions(*natural), expected
            )

        rho = np.linspace(0.0, 1.0, 5)
        eta = np.linspace(0.0, 1.0, 6)
        zeta = np.linspace(0.0, 1.0, 7)
        Rho, Eta, Zeta = np.meshgrid(rho, eta, zeta, indexing="ij")
        N = annular_sector_solid_shape_functions(Rho, Eta, Zeta)
        np.testing.assert_allclose(N.sum(axis=-1), 1.0, atol=1e-14)

    def test_physical_coordinates_match_nodes(self) -> None:
        natural_nodes = [
            (0.0, 0.0, 0.0, self.geometry.inner_radius, self.geometry.theta_start),
            (1.0, 0.0, 0.0, self.geometry.outer_radius, self.geometry.theta_start),
            (1.0, 1.0, 0.0, self.geometry.outer_radius, self.geometry.theta_end),
            (0.0, 1.0, 0.0, self.geometry.inner_radius, self.geometry.theta_end),
            (0.0, 0.0, 1.0, self.geometry.inner_radius, self.geometry.theta_start),
            (1.0, 0.0, 1.0, self.geometry.outer_radius, self.geometry.theta_start),
            (1.0, 1.0, 1.0, self.geometry.outer_radius, self.geometry.theta_end),
            (0.0, 1.0, 1.0, self.geometry.inner_radius, self.geometry.theta_end),
        ]
        for rho, eta, zeta, radius, theta in natural_nodes:
            z = self.geometry.z_bottom + zeta * self.geometry.height
            expected = np.array(
                [
                    self.geometry.center[0] + radius * np.cos(theta),
                    self.geometry.center[1] + radius * np.sin(theta),
                    z,
                ]
            )
            actual = annular_sector_solid_physical_coordinates(
                rho, eta, zeta, self.geometry
            )
            np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_integrated_jacobian_matches_volume(self) -> None:
        points, weights = leggauss(4)
        points = 0.5 * (points + 1.0)
        weights = 0.5 * weights
        volume = 0.0
        for rho, wr in zip(points, weights):
            for eta, wt in zip(points, weights):
                for zeta, wz in zip(points, weights):
                    _, detJ = annular_sector_solid_jacobian_matrix(
                        float(rho), float(eta), float(zeta), self.geometry
                    )
                    volume += wr * wt * wz * detJ
        self.assertAlmostEqual(volume, annular_sector_solid_volume(self.geometry), places=13)

    def test_translation_and_axial_strain(self) -> None:
        translation = np.tile(np.array([3.0, -2.0, 5.0]), 8)
        strain = annular_sector_solid_strain(0.37, 0.61, 0.29, self.geometry, translation)
        np.testing.assert_allclose(strain, np.zeros(6), atol=1e-13)

        nodes = []
        for natural in [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        ]:
            nodes.append(annular_sector_solid_physical_coordinates(*natural, self.geometry))
        nodes = np.asarray(nodes)
        alpha = 0.004
        element_u = np.zeros(24)
        element_u[2::3] = alpha * nodes[:, 2]
        strain = annular_sector_solid_strain(0.37, 0.61, 0.29, self.geometry, element_u)
        np.testing.assert_allclose(strain, [0.0, 0.0, alpha, 0.0, 0.0, 0.0], atol=1e-13)

    def test_B_and_stiffness_shapes(self) -> None:
        B, detJ = annular_sector_solid_B_matrix(0.5, 0.5, 0.5, self.geometry)
        self.assertEqual(B.shape, (6, 24))
        self.assertGreater(detJ, 0.0)

        ke = annular_sector_solid_stiffness(self.geometry, self.material.D)
        self.assertEqual(ke.shape, (24, 24))
        np.testing.assert_allclose(ke, ke.T, atol=1e-11)

    def test_mesh_and_solver_smoke(self) -> None:
        mesh = annular_sector_solid_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            height=0.2,
            radial_divisions=2,
            angular_divisions=4,
            axial_divisions=2,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        self.assertEqual(mesh.element_type, "ANNULAR_SECTOR_SOLID")
        self.assertEqual(mesh.dofs_per_node, 3)
        self.assertEqual(mesh.nodes.shape, (45, 3))
        self.assertEqual(mesh.elements.shape, (16, 8))

        K = assemble_stiffness(mesh, self.material.D)
        loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes))
        prescribed = {}
        for node_id in mesh.node_sets["inner"]:
            i = int(node_id)
            prescribed[3 * i] = 0.0
            prescribed[3 * i + 1] = 0.0
            prescribed[3 * i + 2] = 0.0
        for node_id in mesh.node_sets["outer"]:
            i = int(node_id)
            radial = mesh.nodes[i, :2] / np.linalg.norm(mesh.nodes[i, :2])
            prescribed[3 * i] = 1.0e-4 * radial[0]
            prescribed[3 * i + 1] = 1.0e-4 * radial[1]

        result = solve_dirichlet(K, loads, prescribed)
        self.assertFalse(np.isnan(result.displacement).any())
        self.assertGreater(np.linalg.norm(result.displacement), 0.0)


if __name__ == "__main__":
    unittest.main()
