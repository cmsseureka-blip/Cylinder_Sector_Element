from __future__ import annotations

import numpy as np


def lame_plane_strain_displacement(
    radius: np.ndarray,
    inner_radius: float,
    outer_radius: float,
    pressure_inner: float,
    young_modulus: float,
    poisson_ratio: float,
    pressure_outer: float = 0.0,
) -> np.ndarray:
    """Return radial displacement for a thick cylinder in plane strain."""

    A, B = lame_constants(inner_radius, outer_radius, pressure_inner, pressure_outer)
    r = np.asarray(radius, dtype=float)
    return (1.0 + poisson_ratio) / young_modulus * (
        (1.0 - 2.0 * poisson_ratio) * A * r + B / r
    )


def lame_plane_stress_displacement(
    radius: np.ndarray,
    inner_radius: float,
    outer_radius: float,
    pressure_inner: float,
    young_modulus: float,
    poisson_ratio: float,
    pressure_outer: float = 0.0,
) -> np.ndarray:
    """Return radial displacement for the 2D plane-stress Lame annulus.

    Paper link: Eq. (eq:lame_2d_plane_stress_displacement).
    """

    A, B = lame_constants(inner_radius, outer_radius, pressure_inner, pressure_outer)
    r = np.asarray(radius, dtype=float)
    return ((1.0 - poisson_ratio) * A * r + (1.0 + poisson_ratio) * B / r) / young_modulus


def lame_plane_strain_stress(
    radius: np.ndarray,
    inner_radius: float,
    outer_radius: float,
    pressure_inner: float,
    poisson_ratio: float,
    pressure_outer: float = 0.0,
) -> np.ndarray:
    """Return [sigma_r, sigma_theta, sigma_z] for the Lame plane-strain solution."""

    A, B = lame_constants(inner_radius, outer_radius, pressure_inner, pressure_outer)
    r = np.asarray(radius, dtype=float)
    sigma_r = A - B / (r * r)
    sigma_theta = A + B / (r * r)
    sigma_z = poisson_ratio * (sigma_r + sigma_theta)
    return np.stack([sigma_r, sigma_theta, sigma_z], axis=-1)


def lame_plane_stress_stress(
    radius: np.ndarray,
    inner_radius: float,
    outer_radius: float,
    pressure_inner: float,
    pressure_outer: float = 0.0,
) -> np.ndarray:
    """Return [sigma_R, sigma_theta] for the 2D Lame annulus.

    Paper link: Eq. (eq:lame_2d_stress).
    """

    A, B = lame_constants(inner_radius, outer_radius, pressure_inner, pressure_outer)
    r = np.asarray(radius, dtype=float)
    sigma_r = A - B / (r * r)
    sigma_theta = A + B / (r * r)
    return np.stack([sigma_r, sigma_theta], axis=-1)


def lame_constants(
    inner_radius: float,
    outer_radius: float,
    pressure_inner: float,
    pressure_outer: float = 0.0,
) -> tuple[float, float]:
    """Return the Lame constants A and B for cylindrical stress fields."""

    if inner_radius <= 0.0:
        raise ValueError("inner_radius must be positive")
    if outer_radius <= inner_radius:
        raise ValueError("outer_radius must be greater than inner_radius")

    denom = outer_radius * outer_radius - inner_radius * inner_radius
    A = (
        pressure_inner * inner_radius * inner_radius
        - pressure_outer * outer_radius * outer_radius
    ) / denom
    B = (
        inner_radius
        * inner_radius
        * outer_radius
        * outer_radius
        * (pressure_inner - pressure_outer)
    ) / denom
    return float(A), float(B)
