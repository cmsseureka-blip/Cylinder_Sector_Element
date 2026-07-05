from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlaneStressMaterial:
    """Linear isotropic material under plane stress."""

    young_modulus: float
    poisson_ratio: float

    @property
    def D(self) -> np.ndarray:
        return plane_stress_matrix(self.young_modulus, self.poisson_ratio)


@dataclass(frozen=True)
class SolidMaterial:
    """Linear isotropic material for 3D solid elasticity."""

    young_modulus: float
    poisson_ratio: float

    @property
    def D(self) -> np.ndarray:
        return solid_elasticity_matrix(self.young_modulus, self.poisson_ratio)


def plane_stress_matrix(young_modulus: float, poisson_ratio: float) -> np.ndarray:
    """Return the 3x3 plane-stress constitutive matrix.

    Paper link: Eq. (eq:plane_stress_C), with stress order [sx, sy, txy]
    and engineering strain order [ex, ey, gamma_xy].
    """

    if young_modulus <= 0.0:
        raise ValueError("young_modulus must be positive")
    if not (-1.0 < poisson_ratio < 0.5):
        raise ValueError("poisson_ratio must satisfy -1 < nu < 0.5")

    e = young_modulus
    nu = poisson_ratio
    return e / (1.0 - nu * nu) * np.array(
        [
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)],
        ],
        dtype=float,
    )


def solid_elasticity_matrix(young_modulus: float, poisson_ratio: float) -> np.ndarray:
    """Return the 6x6 3D elasticity matrix for [sx, sy, sz, txy, tyz, tzx]."""

    if young_modulus <= 0.0:
        raise ValueError("young_modulus must be positive")
    if not (-1.0 < poisson_ratio < 0.5):
        raise ValueError("poisson_ratio must satisfy -1 < nu < 0.5")

    e = young_modulus
    nu = poisson_ratio
    factor = e / ((1.0 + nu) * (1.0 - 2.0 * nu))
    shear = 0.5 * (1.0 - 2.0 * nu)
    return factor * np.array(
        [
            [1.0 - nu, nu, nu, 0.0, 0.0, 0.0],
            [nu, 1.0 - nu, nu, 0.0, 0.0, 0.0],
            [nu, nu, 1.0 - nu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, shear, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, shear, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, shear],
        ],
        dtype=float,
    )
