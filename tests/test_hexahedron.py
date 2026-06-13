from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import SolidMaterial  # noqa: E402
from plate_element import h20_annular_sector_solid_mesh, inner_cylindrical_pressure_load
from plate_element.hexahedron import (
    h8_B_matrix,
    h8_stiffness,
    h8_strain,
    h8_volume,
    h20_B_matrix,
    h20_shape_functions,
    h20_stiffness,
    h20_strain,
    h20_volume,
)


class H8ElementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            dtype=float,
        )
        self.material = SolidMaterial(young_modulus=1000.0, poisson_ratio=0.25)

    def test_unit_cube_volume(self) -> None:
        self.assertAlmostEqual(h8_volume(self.coords), 1.0, places=14)

    def test_translation_has_zero_strain(self) -> None:
        element_u = np.tile(np.array([2.0, -3.0, 4.0]), 8)
        strain = h8_strain(self.coords, element_u)
        np.testing.assert_allclose(strain, np.zeros(6), atol=1e-14)

    def test_recovers_linear_strain_in_unit_cube(self) -> None:
        expected = np.array([0.01, -0.02, 0.03, 0.04, -0.05, 0.06])
        u = np.zeros((8, 3))
        x = self.coords[:, 0]
        y = self.coords[:, 1]
        z = self.coords[:, 2]
        u[:, 0] = expected[0] * x + 0.5 * expected[3] * y + 0.5 * expected[5] * z
        u[:, 1] = expected[1] * y + 0.5 * expected[3] * x + 0.5 * expected[4] * z
        u[:, 2] = expected[2] * z + 0.5 * expected[4] * y + 0.5 * expected[5] * x
        strain = h8_strain(self.coords, u.reshape(-1))
        np.testing.assert_allclose(strain, expected, atol=1e-14)

    def test_recovers_linear_strain_in_distorted_brick(self) -> None:
        origin = np.array([0.2, -0.3, 0.4])
        a = np.array([2.0, 0.2, 0.1])
        b = np.array([0.3, 1.4, -0.2])
        c = np.array([0.1, -0.2, 1.6])
        logical = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            dtype=float,
        )
        coords = origin + logical[:, [0]] * a + logical[:, [1]] * b + logical[:, [2]] * c
        expected = np.array([0.01, -0.02, 0.03, 0.04, -0.05, 0.06])
        u = np.zeros((8, 3))
        x = coords[:, 0]
        y = coords[:, 1]
        z = coords[:, 2]
        u[:, 0] = expected[0] * x + 0.5 * expected[3] * y + 0.5 * expected[5] * z
        u[:, 1] = expected[1] * y + 0.5 * expected[3] * x + 0.5 * expected[4] * z
        u[:, 2] = expected[2] * z + 0.5 * expected[4] * y + 0.5 * expected[5] * x
        strain = h8_strain(coords, u.reshape(-1), xi=0.2, eta=-0.3, zeta=0.4)
        np.testing.assert_allclose(strain, expected, atol=1e-14)

    def test_B_and_stiffness_shapes(self) -> None:
        B, detJ = h8_B_matrix(self.coords, 0.0, 0.0, 0.0)
        self.assertEqual(B.shape, (6, 24))
        self.assertGreater(detJ, 0.0)

        ke = h8_stiffness(self.coords, self.material.D)
        self.assertEqual(ke.shape, (24, 24))
        np.testing.assert_allclose(ke, ke.T, atol=1e-11)


class H20ElementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.coords = h20_unit_cube_coords()
        self.material = SolidMaterial(young_modulus=1000.0, poisson_ratio=0.25)

    def test_shape_functions_match_nodes_and_sum_to_one(self) -> None:
        natural_nodes = h20_natural_nodes()
        for i, natural in enumerate(natural_nodes):
            expected = np.zeros(20)
            expected[i] = 1.0
            np.testing.assert_allclose(h20_shape_functions(*natural), expected, atol=1e-14)
        self.assertAlmostEqual(float(np.sum(h20_shape_functions(0.2, -0.3, 0.4))), 1.0)

    def test_unit_cube_volume(self) -> None:
        self.assertAlmostEqual(h20_volume(self.coords), 1.0, places=13)

    def test_translation_has_zero_strain(self) -> None:
        element_u = np.tile(np.array([2.0, -3.0, 4.0]), 20)
        strain = h20_strain(self.coords, element_u)
        np.testing.assert_allclose(strain, np.zeros(6), atol=1e-13)

    def test_recovers_linear_strain_in_unit_cube(self) -> None:
        expected = np.array([0.01, -0.02, 0.03, 0.04, -0.05, 0.06])
        u = np.zeros((20, 3))
        x = self.coords[:, 0]
        y = self.coords[:, 1]
        z = self.coords[:, 2]
        u[:, 0] = expected[0] * x + 0.5 * expected[3] * y + 0.5 * expected[5] * z
        u[:, 1] = expected[1] * y + 0.5 * expected[3] * x + 0.5 * expected[4] * z
        u[:, 2] = expected[2] * z + 0.5 * expected[4] * y + 0.5 * expected[5] * x
        strain = h20_strain(self.coords, u.reshape(-1), xi=0.2, eta=-0.3, zeta=0.4)
        np.testing.assert_allclose(strain, expected, atol=1e-13)

    def test_B_and_stiffness_shapes(self) -> None:
        B, detJ = h20_B_matrix(self.coords, 0.0, 0.0, 0.0)
        self.assertEqual(B.shape, (6, 60))
        self.assertGreater(detJ, 0.0)

        ke = h20_stiffness(self.coords, self.material.D)
        self.assertEqual(ke.shape, (60, 60))
        np.testing.assert_allclose(ke, ke.T, atol=1e-10)

    def test_h20_cylindrical_mesh_and_pressure_load(self) -> None:
        mesh = h20_annular_sector_solid_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            height=0.2,
            radial_divisions=1,
            angular_divisions=2,
            axial_divisions=1,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        self.assertEqual(mesh.element_type, "H20")
        self.assertEqual(mesh.dofs_per_node, 3)
        self.assertEqual(mesh.elements.shape, (2, 20))

        loads = inner_cylindrical_pressure_load(mesh, 2.0e6)
        self.assertFalse(np.isnan(loads).any())
        self.assertGreater(np.linalg.norm(loads), 0.0)


def h20_natural_nodes() -> list[tuple[float, float, float]]:
    return [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
        (0.0, -1.0, -1.0),
        (1.0, 0.0, -1.0),
        (0.0, 1.0, -1.0),
        (-1.0, 0.0, -1.0),
        (0.0, -1.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (-1.0, 0.0, 1.0),
        (-1.0, -1.0, 0.0),
        (1.0, -1.0, 0.0),
        (1.0, 1.0, 0.0),
        (-1.0, 1.0, 0.0),
    ]


def h20_unit_cube_coords() -> np.ndarray:
    natural = np.asarray(h20_natural_nodes(), dtype=float)
    return 0.5 * (natural + 1.0)


if __name__ == "__main__":
    unittest.main()
