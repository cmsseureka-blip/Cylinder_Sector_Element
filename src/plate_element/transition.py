from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

from .sector import trig_angular_shape_derivatives, trig_angular_shape_functions


def transition10_shape_functions(
    xi: float,
    s: float,
    t: float,
    angle: float,
) -> np.ndarray:
    """Return shape functions for a trig-face to linear-face transition solid."""

    x = float(xi)
    tt = float(t)
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    lin = np.array([1.0 - float(s), float(s)], dtype=float)
    n2 = np.array(
        [
            (1.0 - x) * psi[0],
            (1.0 - x) * psi[1],
            (1.0 - x) * psi[2],
            x * lin[0],
            x * lin[1],
        ],
        dtype=float,
    )
    return np.concatenate([(1.0 - tt) * n2, tt * n2])


def transition10_shape_gradients(
    xi: float,
    s: float,
    t: float,
    angle: float,
) -> np.ndarray:
    """Return natural gradients as rows [d/dxi, d/ds, d/dt] and columns nodes."""

    x = float(xi)
    ss = float(s)
    tt = float(t)
    psi = trig_angular_shape_functions(ss, angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(ss, angle)
    lin = np.array([1.0 - ss, ss], dtype=float)
    dlin = np.array([-1.0, 1.0], dtype=float)

    n2 = np.array(
        [
            (1.0 - x) * psi[0],
            (1.0 - x) * psi[1],
            (1.0 - x) * psi[2],
            x * lin[0],
            x * lin[1],
        ],
        dtype=float,
    )
    dn2_dxi = np.array(
        [
            -psi[0],
            -psi[1],
            -psi[2],
            lin[0],
            lin[1],
        ],
        dtype=float,
    )
    dn2_ds = np.array(
        [
            (1.0 - x) * dpsi[0],
            (1.0 - x) * dpsi[1],
            (1.0 - x) * dpsi[2],
            x * dlin[0],
            x * dlin[1],
        ],
        dtype=float,
    )

    gradients = np.zeros((3, 10), dtype=float)
    gradients[0, :5] = (1.0 - tt) * dn2_dxi
    gradients[0, 5:] = tt * dn2_dxi
    gradients[1, :5] = (1.0 - tt) * dn2_ds
    gradients[1, 5:] = tt * dn2_ds
    gradients[2, :5] = -n2
    gradients[2, 5:] = n2
    return gradients


def transition10_B_matrix(
    coords: np.ndarray,
    xi: float,
    s: float,
    t: float,
    angle: float,
) -> tuple[np.ndarray, float]:
    """Return 3D strain-displacement matrix B and det(J) for transition10."""

    xyz = np.asarray(coords, dtype=float)
    if xyz.shape != (10, 3):
        raise ValueError("transition10 coordinates must have shape (10, 3)")
    dN_dnatural = transition10_shape_gradients(xi, s, t, angle)
    J = xyz.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 1.0e-14:
        raise ValueError("transition10 element has non-positive Jacobian")
    dN_dxyz = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((6, 30), dtype=float)
    B[0, 0::3] = dN_dxyz[0]
    B[1, 1::3] = dN_dxyz[1]
    B[2, 2::3] = dN_dxyz[2]
    B[3, 0::3] = dN_dxyz[1]
    B[3, 1::3] = dN_dxyz[0]
    B[4, 1::3] = dN_dxyz[2]
    B[4, 2::3] = dN_dxyz[1]
    B[5, 0::3] = dN_dxyz[2]
    B[5, 2::3] = dN_dxyz[0]
    return B, detJ


def transition10_stiffness(
    coords: np.ndarray,
    D: np.ndarray,
    angle: float,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the 30x30 stiffness matrix for a transition10 element."""

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    ke = np.zeros((30, 30), dtype=float)
    for xi, wx in zip(points, weights):
        for s, ws in zip(points, weights):
            for t, wt in zip(points, weights):
                B, detJ = transition10_B_matrix(coords, float(xi), float(s), float(t), angle)
                ke += wx * ws * wt * detJ * (B.T @ D @ B)
    return ke


def transition10_strain(
    coords: np.ndarray,
    element_u: np.ndarray,
    angle: float,
    xi: float = 0.5,
    s: float = 0.5,
    t: float = 0.5,
) -> np.ndarray:
    """Return [ex, ey, ez, gamma_xy, gamma_yz, gamma_zx] in transition10."""

    B, _ = transition10_B_matrix(coords, xi, s, t, angle)
    u = np.asarray(element_u, dtype=float).reshape(30)
    return B @ u
