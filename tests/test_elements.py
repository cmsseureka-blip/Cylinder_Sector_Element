from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import PlaneStressMaterial, assemble_stiffness, disc_tri_mesh, solve_dirichlet
from plate_element.elements import cst_strain, cst_stiffness, q4_strain, q4_stiffness


def linear_displacement(coords: np.ndarray, eps: np.ndarray) -> np.ndarray:
    uv = np.zeros_like(coords)
    uv[:, 0] = eps[0] * coords[:, 0] + 0.5 * eps[2] * coords[:, 1]
    uv[:, 1] = eps[1] * coords[:, 1] + 0.5 * eps[2] * coords[:, 0]
    return uv.reshape(-1)


class ElementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.material = PlaneStressMaterial(young_modulus=1000.0, poisson_ratio=0.25)

    def test_cst_recovers_linear_strain(self) -> None:
        coords = np.array([[0.0, 0.0], [2.0, 0.2], [0.3, 1.4]])
        expected = np.array([0.01, -0.02, 0.03])
        strain = cst_strain(coords, linear_displacement(coords, expected))
        np.testing.assert_allclose(strain, expected, atol=1e-13)

    def test_q4_recovers_linear_strain(self) -> None:
        coords = np.array([[0.0, 0.0], [2.0, 0.0], [2.1, 1.0], [-0.1, 1.2]])
        expected = np.array([0.01, -0.02, 0.03])
        strain = q4_strain(coords, linear_displacement(coords, expected))
        np.testing.assert_allclose(strain, expected, atol=1e-13)

    def test_element_stiffness_is_symmetric(self) -> None:
        tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        quad = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        for ke in (
            cst_stiffness(tri, self.material.D),
            q4_stiffness(quad, self.material.D),
        ):
            np.testing.assert_allclose(ke, ke.T, atol=1e-12)

    def test_disk_mesh_reproduces_linear_boundary_field(self) -> None:
        eps0 = 1.0e-3
        mesh = disc_tri_mesh(radius=1.0, radial_divisions=4, angular_divisions=24)
        K = assemble_stiffness(mesh, self.material.D, thickness=0.1)
        loads = np.zeros(2 * len(mesh.nodes))

        exact = np.zeros_like(mesh.nodes)
        exact[:, 0] = eps0 * mesh.nodes[:, 0]
        exact[:, 1] = -self.material.poisson_ratio * eps0 * mesh.nodes[:, 1]

        prescribed = {}
        for node_id in mesh.node_sets["outer"]:
            prescribed[2 * int(node_id)] = exact[node_id, 0]
            prescribed[2 * int(node_id) + 1] = exact[node_id, 1]

        result = solve_dirichlet(K, loads, prescribed)
        numerical = result.displacement.reshape((-1, 2))
        max_error = np.max(np.linalg.norm(numerical - exact, axis=1))
        self.assertLess(max_error, 1e-12)


if __name__ == "__main__":
    unittest.main()
