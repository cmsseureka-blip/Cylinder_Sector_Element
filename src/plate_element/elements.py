from __future__ import annotations

import numpy as np


def cst_B_matrix(coords: np.ndarray) -> tuple[np.ndarray, float]:
    """Return B matrix and signed area for a 3-node constant strain triangle."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (3, 2):
        raise ValueError("CST coords must have shape (3, 2)")

    x1, y1 = xy[0]
    x2, y2 = xy[1]
    x3, y3 = xy[2]
    signed_area = 0.5 * (
        x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)
    )
    if abs(signed_area) <= 1e-14:
        raise ValueError("CST element has near-zero area")

    b = np.array([y2 - y3, y3 - y1, y1 - y2], dtype=float)
    c = np.array([x3 - x2, x1 - x3, x2 - x1], dtype=float)

    B = np.zeros((3, 6), dtype=float)
    B[0, 0::2] = b
    B[1, 1::2] = c
    B[2, 0::2] = c
    B[2, 1::2] = b
    B /= 2.0 * signed_area
    return B, signed_area


def cst_stiffness(coords: np.ndarray, D: np.ndarray, thickness: float = 1.0) -> np.ndarray:
    """Return the 6x6 stiffness matrix for a CST element."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    B, signed_area = cst_B_matrix(coords)
    return thickness * abs(signed_area) * (B.T @ D @ B)


def cst_strain(coords: np.ndarray, element_u: np.ndarray) -> np.ndarray:
    """Return constant engineering strain [ex, ey, gamma_xy] for a CST element."""

    B, _ = cst_B_matrix(coords)
    u = np.asarray(element_u, dtype=float).reshape(6)
    return B @ u


def q4_shape_derivatives(xi: float, eta: float) -> np.ndarray:
    """Return dN/dxi and dN/deta for a bilinear quadrilateral."""

    return 0.25 * np.array(
        [
            [-(1.0 - eta), 1.0 - eta, 1.0 + eta, -(1.0 + eta)],
            [-(1.0 - xi), -(1.0 + xi), 1.0 + xi, 1.0 - xi],
        ],
        dtype=float,
    )


def q4_B_matrix(coords: np.ndarray, xi: float, eta: float) -> tuple[np.ndarray, float]:
    """Return B matrix and det(J) for a 4-node bilinear quadrilateral."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (4, 2):
        raise ValueError("Q4 coords must have shape (4, 2)")

    dN_dparam = q4_shape_derivatives(xi, eta)
    J = dN_dparam @ xy
    detJ = float(np.linalg.det(J))
    if detJ <= 1e-14:
        raise ValueError("Q4 element has non-positive Jacobian")

    dN_dxy = np.linalg.inv(J) @ dN_dparam
    B = np.zeros((3, 8), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def q4_stiffness(coords: np.ndarray, D: np.ndarray, thickness: float = 1.0) -> np.ndarray:
    """Return the 8x8 stiffness matrix for a Q4 element using 2x2 Gauss quadrature."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")

    ke = np.zeros((8, 8), dtype=float)
    a = 1.0 / np.sqrt(3.0)
    for xi in (-a, a):
        for eta in (-a, a):
            B, detJ = q4_B_matrix(coords, xi, eta)
            ke += thickness * detJ * (B.T @ D @ B)
    return ke


def q4_strain(coords: np.ndarray, element_u: np.ndarray, xi: float = 0.0, eta: float = 0.0) -> np.ndarray:
    """Return engineering strain [ex, ey, gamma_xy] in a Q4 element."""

    B, _ = q4_B_matrix(coords, xi, eta)
    u = np.asarray(element_u, dtype=float).reshape(8)
    return B @ u
