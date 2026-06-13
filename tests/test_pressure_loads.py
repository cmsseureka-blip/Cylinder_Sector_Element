from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    annular_sector_solid_mesh,
    h8_annular_sector_solid_mesh,
    inner_cylindrical_pressure_load,
    lame_plane_strain_displacement,
    lame_plane_strain_stress,
)


class PressureLoadTests(unittest.TestCase):
    def test_curved_inner_pressure_resultant_matches_exact_quarter_cylinder(self) -> None:
        pressure = 2.0e6
        inner_radius = 0.5
        height = 0.25
        mesh = annular_sector_solid_mesh(
            inner_radius=inner_radius,
            outer_radius=1.0,
            height=height,
            radial_divisions=1,
            angular_divisions=3,
            axial_divisions=1,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        loads = inner_cylindrical_pressure_load(mesh, pressure, quadrature_order=8)
        resultant = loads.reshape((-1, 3)).sum(axis=0)
        expected = np.array([pressure * inner_radius * height, pressure * inner_radius * height, 0.0])
        np.testing.assert_allclose(resultant, expected, rtol=1e-12, atol=1e-7)

    def test_h8_inner_pressure_load_is_finite(self) -> None:
        mesh = h8_annular_sector_solid_mesh(
            inner_radius=0.5,
            outer_radius=1.0,
            height=0.25,
            radial_divisions=1,
            angular_divisions=1,
            axial_divisions=1,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        loads = inner_cylindrical_pressure_load(mesh, 2.0e6)
        self.assertFalse(np.isnan(loads).any())
        self.assertGreater(np.linalg.norm(loads), 0.0)

    def test_lame_plane_strain_solution_shapes(self) -> None:
        radii = np.array([0.5, 0.75, 1.0])
        u = lame_plane_strain_displacement(radii, 0.5, 1.0, 5.0e6, 210.0e9, 0.3)
        stress = lame_plane_strain_stress(radii, 0.5, 1.0, 5.0e6, 0.3)
        self.assertEqual(u.shape, (3,))
        self.assertEqual(stress.shape, (3, 3))
        self.assertAlmostEqual(stress[0, 0], -5.0e6)
        self.assertAlmostEqual(stress[-1, 0], 0.0)


if __name__ == "__main__":
    unittest.main()
