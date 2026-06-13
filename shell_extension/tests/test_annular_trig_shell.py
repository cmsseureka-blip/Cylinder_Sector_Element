from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from plate_element import solve_dirichlet  # noqa: E402
from plate_element.solver import element_dofs  # noqa: E402
from shell_extension import (  # noqa: E402
    AnnularSectorTrigShellGeometry,
    MindlinShellMaterial,
    annular_sector_trig_shell_B_matrices,
    annular_sector_trig_shell_mesh,
    annular_sector_trig_shell_shape_functions,
    annular_sector_trig_shell_stiffness,
    annular_sector_trig_shell_strains,
    assemble_shell_stiffness,
    assemble_q4_flat_shell_stiffness,
    shell_element_results,
    q4_flat_shell_B_matrices,
    q4_flat_shell_mesh,
    q4_flat_shell_stiffness,
    q4_transverse_pressure_load,
    transverse_pressure_load,
    variable_transverse_pressure_load,
)


class AnnularTrigShellTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mesh = annular_sector_trig_shell_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=1,
            angular_divisions=1,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        self.coords = self.mesh.nodes[self.mesh.elements[0]]
        self.geometry = AnnularSectorTrigShellGeometry.from_nodes(
            self.mesh.metadata["center"],
            self.coords,
        )
        self.material = MindlinShellMaterial(
            young_modulus=1000.0,
            poisson_ratio=0.25,
            thickness=0.1,
        )

    def test_shape_functions_match_nodes_and_sum_to_one(self) -> None:
        angle = 0.5 * np.pi
        points = [
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 0.5),
            (1.0, 0.5),
            (0.0, 1.0),
            (1.0, 1.0),
        ]
        for local, point in enumerate(points):
            expected = np.zeros(6)
            expected[local] = 1.0
            np.testing.assert_allclose(
                annular_sector_trig_shell_shape_functions(*point, angle),
                expected,
                atol=1e-14,
            )

        r = np.linspace(0.0, 1.0, 5)
        s = np.linspace(0.0, 1.0, 6)
        R, S = np.meshgrid(r, s, indexing="ij")
        N = annular_sector_trig_shell_shape_functions(R, S, angle)
        np.testing.assert_allclose(N.sum(axis=-1), 1.0, atol=1e-14)

    def test_B_and_stiffness_shapes(self) -> None:
        B = annular_sector_trig_shell_B_matrices(0.37, 0.61, self.geometry, self.coords)
        self.assertEqual(B.membrane.shape, (3, 30))
        self.assertEqual(B.bending.shape, (3, 30))
        self.assertEqual(B.shear.shape, (2, 30))
        self.assertGreater(B.det_jacobian, 0.0)

        ke = annular_sector_trig_shell_stiffness(self.geometry, self.coords, self.material)
        self.assertEqual(ke.shape, (30, 30))
        np.testing.assert_allclose(ke, ke.T, atol=1e-10)

    def test_membrane_patch_strain_is_recovered(self) -> None:
        strain = np.array([1.0e-3, -2.0e-4, 3.0e-4])
        u = np.zeros((6, 5), dtype=float)
        x = self.coords[:, 0]
        y = self.coords[:, 1]
        u[:, 0] = strain[0] * x + 0.5 * strain[2] * y
        u[:, 1] = strain[1] * y + 0.5 * strain[2] * x

        recovered = annular_sector_trig_shell_strains(
            0.37,
            0.61,
            self.geometry,
            self.coords,
            u.reshape(-1),
        )
        np.testing.assert_allclose(recovered.membrane, strain, atol=2e-14)
        np.testing.assert_allclose(recovered.curvature, np.zeros(3), atol=1e-14)
        np.testing.assert_allclose(recovered.shear, np.zeros(2), atol=1e-14)

    def test_constant_curvature_and_zero_shear_tilt_are_recovered(self) -> None:
        curvature = np.array([2.0e-3, -1.0e-3, 4.0e-4])
        u = np.zeros((6, 5), dtype=float)
        x = self.coords[:, 0]
        y = self.coords[:, 1]
        u[:, 3] = curvature[0] * x + 0.5 * curvature[2] * y
        u[:, 4] = curvature[1] * y + 0.5 * curvature[2] * x

        recovered = annular_sector_trig_shell_strains(
            0.41,
            0.73,
            self.geometry,
            self.coords,
            u.reshape(-1),
        )
        np.testing.assert_allclose(recovered.curvature, curvature, atol=2e-14)

        tilt = np.zeros((6, 5), dtype=float)
        tilt[:, 2] = 0.012 * x - 0.007 * y
        tilt[:, 3] = -0.012
        tilt[:, 4] = 0.007
        recovered = annular_sector_trig_shell_strains(
            0.41,
            0.73,
            self.geometry,
            self.coords,
            tilt.reshape(-1),
        )
        np.testing.assert_allclose(recovered.shear, np.zeros(2), atol=2e-14)

    def test_rigid_in_plane_rotation_has_zero_membrane_energy(self) -> None:
        K = annular_sector_trig_shell_stiffness(self.geometry, self.coords, self.material)
        u = np.zeros((6, 5), dtype=float)
        u[:, 0] = -self.coords[:, 1]
        u[:, 1] = self.coords[:, 0]
        energy = abs(float(u.reshape(-1) @ (K @ u.reshape(-1))))
        scale = float(np.max(np.abs(np.linalg.eigvalsh(K))) * (u.reshape(-1) @ u.reshape(-1)))
        self.assertLess(energy / scale, 1e-12)

    def test_mesh_assembly_pressure_and_results_smoke(self) -> None:
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=2,
            angular_divisions=3,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        self.assertEqual(mesh.element_type, "ANNULAR_SECTOR_TRIG_SHELL")
        self.assertEqual(mesh.dofs_per_node, 5)
        self.assertEqual(mesh.elements.shape[1], 6)

        K = assemble_shell_stiffness(mesh, self.material)
        self.assertEqual(K.shape, (5 * len(mesh.nodes), 5 * len(mesh.nodes)))
        loads = transverse_pressure_load(mesh, pressure=10.0)

        prescribed: dict[int, float] = {}
        for node_id in mesh.node_sets["inner"]:
            base = 5 * int(node_id)
            for offset in range(5):
                prescribed[base + offset] = 0.0

        result = solve_dirichlet(K, loads, prescribed)
        self.assertFalse(np.isnan(result.displacement).any())
        self.assertGreater(np.linalg.norm(result.displacement[2::5]), 0.0)

        data = shell_element_results(mesh, result.displacement, self.material)
        self.assertEqual(data["membrane_strain"].shape, (len(mesh.elements), 3))
        self.assertEqual(data["curvature"].shape, (len(mesh.elements), 3))
        self.assertEqual(data["shear_strain"].shape, (len(mesh.elements), 2))

    def test_variable_pressure_matches_constant_pressure_resultant(self) -> None:
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=2,
            angular_divisions=4,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        constant = transverse_pressure_load(mesh, pressure=3.0)
        variable = variable_transverse_pressure_load(mesh, lambda _x, _y: 3.0)
        np.testing.assert_allclose(variable, constant, atol=1e-12)

    def test_q4_flat_shell_ablation_element_smoke(self) -> None:
        mesh = q4_flat_shell_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=2,
            angular_divisions=4,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        self.assertEqual(mesh.element_type, "Q4_FLAT_SHELL")
        self.assertEqual(mesh.dofs_per_node, 5)
        self.assertEqual(mesh.elements.shape[1], 4)

        coords = mesh.nodes[mesh.elements[0]]
        B = q4_flat_shell_B_matrices(0.0, 0.0, coords)
        self.assertEqual(B.membrane.shape, (3, 20))
        self.assertEqual(B.bending.shape, (3, 20))
        self.assertEqual(B.shear.shape, (2, 20))
        self.assertGreater(B.det_jacobian, 0.0)

        ke = q4_flat_shell_stiffness(coords, self.material)
        self.assertEqual(ke.shape, (20, 20))
        np.testing.assert_allclose(ke, ke.T, atol=1e-10)

        K = assemble_q4_flat_shell_stiffness(mesh, self.material)
        loads = q4_transverse_pressure_load(mesh, pressure=1.0)
        self.assertEqual(K.shape, (5 * len(mesh.nodes), 5 * len(mesh.nodes)))
        self.assertEqual(loads.shape, (5 * len(mesh.nodes),))

    def test_projected_shear_reduces_thin_plate_locking(self) -> None:
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=2,
            angular_divisions=8,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        material = MindlinShellMaterial(
            young_modulus=1.0e6,
            poisson_ratio=0.3,
            thickness=0.02,
        )
        loads = transverse_pressure_load(mesh, pressure=1.0)
        prescribed: dict[int, float] = {}
        for node_id in mesh.node_sets["inner"]:
            base = 5 * int(node_id)
            for offset in range(5):
                prescribed[base + offset] = 0.0
        for node_id in mesh.node_sets["theta_start"]:
            base = 5 * int(node_id)
            prescribed.setdefault(base + 1, 0.0)
            prescribed.setdefault(base + 4, 0.0)
        for node_id in mesh.node_sets["theta_end"]:
            base = 5 * int(node_id)
            prescribed.setdefault(base, 0.0)
            prescribed.setdefault(base + 3, 0.0)

        K_full = assemble_shell_stiffness(mesh, material, shear_treatment="full")
        K_projected = assemble_shell_stiffness(mesh, material)
        K_mitc = assemble_shell_stiffness(mesh, material, shear_treatment="mitc")
        w_full = solve_dirichlet(K_full, loads, prescribed).displacement[2::5]
        w_projected = solve_dirichlet(K_projected, loads, prescribed).displacement[2::5]
        w_mitc = solve_dirichlet(K_mitc, loads, prescribed).displacement[2::5]

        outer_full = float(np.mean(w_full[mesh.node_sets["outer"]]))
        outer_projected = float(np.mean(w_projected[mesh.node_sets["outer"]]))
        outer_mitc = float(np.mean(w_mitc[mesh.node_sets["outer"]]))
        self.assertGreater(outer_projected, 2.0 * outer_full)
        self.assertGreater(outer_mitc, outer_projected)

    def test_mitc_shear_treatment_has_six_rigid_modes(self) -> None:
        K = annular_sector_trig_shell_stiffness(
            self.geometry,
            self.coords,
            self.material,
            shear_treatment="mitc",
        )
        eigvals = np.linalg.eigvalsh(0.5 * (K + K.T))
        tolerance = 1.0e-8 * max(float(np.max(np.abs(eigvals))), 1.0)
        self.assertEqual(int(np.count_nonzero(eigvals < tolerance)), 6)


if __name__ == "__main__":
    unittest.main()
