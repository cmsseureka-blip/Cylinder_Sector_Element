from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import PlaneStressMaterial, SectorGeometry
from plate_element import assemble_stiffness, sector_mesh
from plate_element.sector import (
    sector_B_matrix,
    sector_area,
    sector_jacobian_matrix,
    sector_shape_functions,
    sector_stiffness,
    sector_strain,
)


class SectorElementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = SectorGeometry.from_nodes(
            np.array([0.0, 0.0]),
            np.array([2.0, 0.0]),
            np.array([0.0, 2.0]),
        )
        self.material = PlaneStressMaterial(young_modulus=1000.0, poisson_ratio=0.25)

    def test_shape_functions_match_nodes(self) -> None:
        np.testing.assert_allclose(sector_shape_functions(0.0, 0.0), [1.0, 0.0, 0.0])
        np.testing.assert_allclose(sector_shape_functions(1.0, 0.0), [0.0, 1.0, 0.0])
        np.testing.assert_allclose(sector_shape_functions(1.0, 1.0), [0.0, 0.0, 1.0])

    def test_shape_functions_sum_to_one(self) -> None:
        rho = np.linspace(0.0, 1.0, 11)
        eta = np.linspace(0.0, 1.0, 13)
        Rho, Eta = np.meshgrid(rho, eta)
        N = sector_shape_functions(Rho, Eta)
        np.testing.assert_allclose(N.sum(axis=-1), 1.0, atol=1e-14)

    def test_integrated_jacobian_matches_sector_area(self) -> None:
        points, weights = leggauss(4)
        points = 0.5 * (points + 1.0)
        weights = 0.5 * weights
        area = 0.0
        for rho, wr in zip(points, weights):
            for eta, wt in zip(points, weights):
                _, detJ = sector_jacobian_matrix(float(rho), float(eta), self.geometry)
                area += wr * wt * detJ
        self.assertAlmostEqual(area, sector_area(self.geometry), places=13)

    def test_translation_has_zero_strain(self) -> None:
        element_u = np.array([3.0, -2.0, 3.0, -2.0, 3.0, -2.0])
        strain = sector_strain(0.37, 0.61, self.geometry, element_u)
        np.testing.assert_allclose(strain, np.zeros(3), atol=1e-13)

    def test_sector_B_and_stiffness_shapes(self) -> None:
        B, detJ = sector_B_matrix(0.5, 0.5, self.geometry)
        self.assertEqual(B.shape, (3, 6))
        self.assertGreater(detJ, 0.0)

        ke = sector_stiffness(self.geometry, self.material.D)
        self.assertEqual(ke.shape, (6, 6))
        np.testing.assert_allclose(ke, ke.T, atol=1e-11)

    def test_sector_mesh_fills_disk_center(self) -> None:
        mesh = sector_mesh(radius=1.25, angular_divisions=10)
        self.assertEqual(mesh.element_type, "SECTOR")
        self.assertEqual(mesh.nodes.shape, (11, 2))
        self.assertEqual(mesh.elements.shape, (10, 3))
        np.testing.assert_array_equal(mesh.node_sets["center"], [0])
        self.assertTrue(mesh.metadata["periodic_angle"])

        center = np.asarray(mesh.metadata["center"], dtype=float)
        area = 0.0
        for conn in mesh.elements:
            geometry = SectorGeometry.from_nodes(center, mesh.nodes[conn[1]], mesh.nodes[conn[2]])
            area += sector_area(geometry)
        self.assertAlmostEqual(area, np.pi * 1.25 * 1.25, places=13)

        K = assemble_stiffness(mesh, self.material.D, thickness=0.1)
        self.assertEqual(K.shape, (22, 22))
        self.assertGreater(K.nnz, 0)


if __name__ == "__main__":
    unittest.main()
