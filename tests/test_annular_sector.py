from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorGeometry,
    PlaneStressMaterial,
    annular_sector_mesh,
    assemble_stiffness,
    solve_dirichlet,
)
from plate_element.sector import (
    annular_sector_B_matrix,
    annular_sector_area,
    annular_sector_jacobian_matrix,
    annular_sector_physical_coordinates,
    annular_sector_shape_functions,
    annular_sector_stiffness,
    annular_sector_strain,
)


class AnnularSectorElementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = AnnularSectorGeometry(
            center=(1.0, -0.5),
            inner_radius=0.7,
            outer_radius=2.0,
            theta_start=0.2,
            theta_end=1.4,
        )
        self.material = PlaneStressMaterial(young_modulus=1000.0, poisson_ratio=0.25)

    def test_shape_functions_match_nodes(self) -> None:
        np.testing.assert_allclose(
            annular_sector_shape_functions(0.0, 0.0), [1.0, 0.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(
            annular_sector_shape_functions(1.0, 0.0), [0.0, 1.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(
            annular_sector_shape_functions(1.0, 1.0), [0.0, 0.0, 1.0, 0.0]
        )
        np.testing.assert_allclose(
            annular_sector_shape_functions(0.0, 1.0), [0.0, 0.0, 0.0, 1.0]
        )

    def test_shape_functions_sum_to_one(self) -> None:
        rho = np.linspace(0.0, 1.0, 11)
        eta = np.linspace(0.0, 1.0, 13)
        Rho, Eta = np.meshgrid(rho, eta)
        N = annular_sector_shape_functions(Rho, Eta)
        np.testing.assert_allclose(N.sum(axis=-1), 1.0, atol=1e-14)

    def test_physical_coordinates_match_arc_nodes(self) -> None:
        points = [
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
        ]
        radii = [
            self.geometry.inner_radius,
            self.geometry.outer_radius,
            self.geometry.outer_radius,
            self.geometry.inner_radius,
        ]
        angles = [
            self.geometry.theta_start,
            self.geometry.theta_start,
            self.geometry.theta_end,
            self.geometry.theta_end,
        ]
        for point, radius, theta in zip(points, radii, angles):
            expected = np.array(
                [
                    self.geometry.center[0] + radius * np.cos(theta),
                    self.geometry.center[1] + radius * np.sin(theta),
                ]
            )
            actual = annular_sector_physical_coordinates(*point, self.geometry)
            np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_integrated_jacobian_matches_annular_sector_area(self) -> None:
        points, weights = leggauss(4)
        points = 0.5 * (points + 1.0)
        weights = 0.5 * weights
        area = 0.0
        for rho, wr in zip(points, weights):
            for eta, wt in zip(points, weights):
                _, detJ = annular_sector_jacobian_matrix(
                    float(rho), float(eta), self.geometry
                )
                area += wr * wt * detJ
        self.assertAlmostEqual(area, annular_sector_area(self.geometry), places=13)

    def test_translation_has_zero_strain(self) -> None:
        element_u = np.array([3.0, -2.0, 3.0, -2.0, 3.0, -2.0, 3.0, -2.0])
        strain = annular_sector_strain(0.37, 0.61, self.geometry, element_u)
        np.testing.assert_allclose(strain, np.zeros(3), atol=1e-13)

    def test_B_and_stiffness_shapes(self) -> None:
        B, detJ = annular_sector_B_matrix(0.5, 0.5, self.geometry)
        self.assertEqual(B.shape, (3, 8))
        self.assertGreater(detJ, 0.0)

        ke = annular_sector_stiffness(self.geometry, self.material.D)
        self.assertEqual(ke.shape, (8, 8))
        np.testing.assert_allclose(ke, ke.T, atol=1e-11)

    def test_mesh_and_solver_smoke(self) -> None:
        mesh = annular_sector_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=2,
            angular_divisions=4,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        self.assertEqual(mesh.element_type, "ANNULAR_SECTOR")
        self.assertEqual(mesh.nodes.shape, (15, 2))
        self.assertEqual(mesh.elements.shape, (8, 4))

        K = assemble_stiffness(mesh, self.material.D, thickness=0.1)
        loads = np.zeros(2 * len(mesh.nodes))
        prescribed = {}
        for node_id in mesh.node_sets["inner"]:
            prescribed[2 * int(node_id)] = 0.0
            prescribed[2 * int(node_id) + 1] = 0.0
        for node_id in mesh.node_sets["outer"]:
            i = int(node_id)
            radial = mesh.nodes[i] / np.linalg.norm(mesh.nodes[i])
            prescribed[2 * i] = 1.0e-4 * radial[0]
            prescribed[2 * i + 1] = 1.0e-4 * radial[1]

        result = solve_dirichlet(K, loads, prescribed)
        self.assertFalse(np.isnan(result.displacement).any())
        self.assertGreater(np.linalg.norm(result.displacement), 0.0)

    def test_periodic_full_annulus_mesh_assembles(self) -> None:
        mesh = annular_sector_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=2,
            angular_divisions=12,
        )
        self.assertEqual(mesh.nodes.shape, (36, 2))
        self.assertEqual(mesh.elements.shape, (24, 4))
        self.assertTrue(mesh.metadata["periodic_angle"])

        K = assemble_stiffness(mesh, self.material.D, thickness=0.1)
        self.assertEqual(K.shape, (72, 72))
        self.assertGreater(K.nnz, 0)


if __name__ == "__main__":
    unittest.main()
