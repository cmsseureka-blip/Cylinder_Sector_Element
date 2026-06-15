from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

from .sector import trig_angular_shape_derivatives, trig_angular_shape_functions


def split_linear_basis(s: float) -> np.ndarray:
    """Return a three-node split-linear basis over s in [0, 1]."""

    ss = float(s)
    if ss <= 0.5:
        return np.array([1.0 - 2.0 * ss, 2.0 * ss, 0.0], dtype=float)
    return np.array([0.0, 2.0 * (1.0 - ss), 2.0 * ss - 1.0], dtype=float)


def split_linear_basis_derivatives(s: float) -> np.ndarray:
    """Return d/ds of the split-linear basis over s in [0, 1]."""

    if float(s) <= 0.5:
        return np.array([-2.0, 2.0, 0.0], dtype=float)
    return np.array([0.0, -2.0, 2.0], dtype=float)


def split_linear_basis_at(s: float, s_mid: float) -> np.ndarray:
    """Return a split-linear basis with the middle node at s_mid."""

    ss = float(s)
    sm = float(s_mid)
    if not 0.0 < sm < 1.0:
        raise ValueError("s_mid must lie inside (0, 1)")
    if ss <= sm:
        return np.array([(sm - ss) / sm, ss / sm, 0.0], dtype=float)
    return np.array([0.0, (1.0 - ss) / (1.0 - sm), (ss - sm) / (1.0 - sm)], dtype=float)


def split_linear_basis_derivatives_at(s: float, s_mid: float) -> np.ndarray:
    """Return d/ds of the split-linear basis with the middle node at s_mid."""

    sm = float(s_mid)
    if not 0.0 < sm < 1.0:
        raise ValueError("s_mid must lie inside (0, 1)")
    if float(s) <= sm:
        return np.array([-1.0 / sm, 1.0 / sm, 0.0], dtype=float)
    return np.array([0.0, -1.0 / (1.0 - sm), 1.0 / (1.0 - sm)], dtype=float)


def trig_angular_shape_functions_at(s: float, angle: float, s_mid: float) -> np.ndarray:
    """Return trig basis functions for angular nodes at s=0, s_mid, and s=1."""

    a = float(angle)
    sm = float(s_mid)
    if not 0.0 < sm < 1.0:
        raise ValueError("s_mid must lie inside (0, 1)")
    alpha_nodes = np.array([0.0, sm * a, a], dtype=float)
    interpolation = np.column_stack(
        [
            np.ones(3, dtype=float),
            np.cos(alpha_nodes),
            np.sin(alpha_nodes),
        ]
    )
    det = float(np.linalg.det(interpolation))
    if abs(det) <= 1.0e-14:
        raise ValueError("generalized trigonometric angular basis is singular")
    alpha = a * float(s)
    basis = np.array([1.0, np.cos(alpha), np.sin(alpha)], dtype=float)
    return basis @ np.linalg.inv(interpolation)


def trig_angular_shape_derivatives_at(s: float, angle: float, s_mid: float) -> np.ndarray:
    """Return d/ds of the generalized trigonometric angular basis."""

    a = float(angle)
    sm = float(s_mid)
    if not 0.0 < sm < 1.0:
        raise ValueError("s_mid must lie inside (0, 1)")
    alpha_nodes = np.array([0.0, sm * a, a], dtype=float)
    interpolation = np.column_stack(
        [
            np.ones(3, dtype=float),
            np.cos(alpha_nodes),
            np.sin(alpha_nodes),
        ]
    )
    det = float(np.linalg.det(interpolation))
    if abs(det) <= 1.0e-14:
        raise ValueError("generalized trigonometric angular basis is singular")
    alpha = a * float(s)
    dbasis = np.array([0.0, -a * np.sin(alpha), a * np.cos(alpha)], dtype=float)
    return dbasis @ np.linalg.inv(interpolation)


def transition4_shape_functions(xi: float, s: float) -> np.ndarray:
    """Return shape functions for a 2D linear-edge to linear-edge transition."""

    x = float(xi)
    ss = float(s)
    return np.array(
        [
            (1.0 - x) * (1.0 - ss),
            (1.0 - x) * ss,
            x * (1.0 - ss),
            x * ss,
        ],
        dtype=float,
    )


def transition4_shape_gradients(xi: float, s: float) -> np.ndarray:
    """Return natural gradients as rows [d/dxi, d/ds] and columns nodes."""

    x = float(xi)
    ss = float(s)
    return np.array(
        [
            [-(1.0 - ss), -ss, 1.0 - ss, ss],
            [-(1.0 - x), 1.0 - x, -x, x],
        ],
        dtype=float,
    )


def transition4_B_matrix(
    coords: np.ndarray,
    xi: float,
    s: float,
) -> tuple[np.ndarray, float]:
    """Return plane-stress B matrix and det(J) for the transition4 element."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (4, 2):
        raise ValueError("transition4 coordinates must have shape (4, 2)")
    dN_dnatural = transition4_shape_gradients(xi, s)
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 1.0e-14:
        raise ValueError("transition4 element has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    B = np.zeros((3, 8), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def transition4_stiffness(
    coords: np.ndarray,
    D: np.ndarray,
    thickness: float = 1.0,
    quadrature_order: int = 2,
) -> np.ndarray:
    """Return the 8x8 stiffness matrix for a transition4 element."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    ke = np.zeros((8, 8), dtype=float)
    for xi, wx in zip(points, weights):
        for s, ws in zip(points, weights):
            B, detJ = transition4_B_matrix(coords, float(xi), float(s))
            ke += thickness * wx * ws * detJ * (B.T @ D @ B)
    return ke


def transition4_strain(
    coords: np.ndarray,
    element_u: np.ndarray,
    xi: float = 0.5,
    s: float = 0.5,
) -> np.ndarray:
    """Return [ex, ey, gamma_xy] in a transition4 element."""

    B, _ = transition4_B_matrix(coords, xi, s)
    u = np.asarray(element_u, dtype=float).reshape(8)
    return B @ u


def transition4c_shape_functions(xi: float, s: float, angle: float) -> np.ndarray:
    """Return shape functions for a collapsed curved-edge four-node element."""

    x = float(xi)
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    return np.array(
        [
            (1.0 - x) * psi[0],
            (1.0 - x) * psi[1],
            (1.0 - x) * psi[2],
            x,
        ],
        dtype=float,
    )


def transition4c_shape_gradients(xi: float, s: float, angle: float) -> np.ndarray:
    """Return natural gradients as rows [d/dxi, d/ds] and columns nodes."""

    x = float(xi)
    ss = float(s)
    psi = trig_angular_shape_functions(ss, angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(ss, angle)
    return np.array(
        [
            [-psi[0], -psi[1], -psi[2], 1.0],
            [(1.0 - x) * dpsi[0], (1.0 - x) * dpsi[1], (1.0 - x) * dpsi[2], 0.0],
        ],
        dtype=float,
    )


def transition4c_B_matrix(
    coords: np.ndarray,
    xi: float,
    s: float,
    angle: float,
) -> tuple[np.ndarray, float]:
    """Return plane-stress B matrix and det(J) for the collapsed curved T4C element."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (4, 2):
        raise ValueError("transition4c coordinates must have shape (4, 2)")
    dN_dnatural = transition4c_shape_gradients(xi, s, angle)
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 1.0e-14:
        raise ValueError("transition4c element has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    B = np.zeros((3, 8), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def transition4c_stiffness(
    coords: np.ndarray,
    D: np.ndarray,
    angle: float,
    thickness: float = 1.0,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the 8x8 stiffness matrix for the collapsed curved T4C element."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    ke = np.zeros((8, 8), dtype=float)
    for xi, wx in zip(points, weights):
        for s, ws in zip(points, weights):
            B, detJ = transition4c_B_matrix(coords, float(xi), float(s), angle)
            ke += thickness * wx * ws * detJ * (B.T @ D @ B)
    return ke


def transition4c_strain(
    coords: np.ndarray,
    element_u: np.ndarray,
    angle: float,
    xi: float = 0.5,
    s: float = 0.5,
) -> np.ndarray:
    """Return [ex, ey, gamma_xy] in a collapsed curved T4C element."""

    B, _ = transition4c_B_matrix(coords, xi, s, angle)
    u = np.asarray(element_u, dtype=float).reshape(8)
    return B @ u


def transition6c_shape_functions(xi: float, s: float, angle: float) -> np.ndarray:
    """Return shape functions for a curved-edge corner element with split outer edges."""

    r = float(xi)
    ss = float(s)
    psi = trig_angular_shape_functions(ss, angle).reshape(3)
    lam = split_linear_basis(r)
    return np.array(
        [
            lam[0] * psi[0],
            lam[0] * psi[1],
            lam[0] * psi[2],
            lam[2],
            lam[1] * (1.0 - ss),
            lam[1] * ss,
        ],
        dtype=float,
    )


def transition6c_shape_gradients(xi: float, s: float, angle: float) -> np.ndarray:
    """Return natural gradients as rows [d/dxi, d/ds] and columns nodes."""

    r = float(xi)
    ss = float(s)
    psi = trig_angular_shape_functions(ss, angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(ss, angle)
    lam = split_linear_basis(r)
    dlam = split_linear_basis_derivatives(r)
    return np.array(
        [
            [
                dlam[0] * psi[0],
                dlam[0] * psi[1],
                dlam[0] * psi[2],
                dlam[2],
                dlam[1] * (1.0 - ss),
                dlam[1] * ss,
            ],
            [
                lam[0] * dpsi[0],
                lam[0] * dpsi[1],
                lam[0] * dpsi[2],
                0.0,
                -lam[1],
                lam[1],
            ],
        ],
        dtype=float,
    )


def transition6c_B_matrix(
    coords: np.ndarray,
    xi: float,
    s: float,
    angle: float,
) -> tuple[np.ndarray, float]:
    """Return plane-stress B matrix and det(J) for the curved-corner T6C element."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (6, 2):
        raise ValueError("transition6c coordinates must have shape (6, 2)")
    dN_dnatural = transition6c_shape_gradients(xi, s, angle)
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 1.0e-14:
        raise ValueError("transition6c element has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    B = np.zeros((3, 12), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def transition6c_stiffness(
    coords: np.ndarray,
    D: np.ndarray,
    angle: float,
    thickness: float = 1.0,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the 12x12 stiffness matrix for the curved-corner T6C element."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    ke = np.zeros((12, 12), dtype=float)
    for r0, r1 in ((0.0, 0.5), (0.5, 1.0)):
        for rhat, wr in zip(points, weights):
            xi = r0 + (r1 - r0) * rhat
            for s, ws in zip(points, weights):
                B, detJ = transition6c_B_matrix(coords, float(xi), float(s), angle)
                ke += thickness * (r1 - r0) * wr * ws * detJ * (B.T @ D @ B)
    return ke


def transition6c_strain(
    coords: np.ndarray,
    element_u: np.ndarray,
    angle: float,
    xi: float = 0.5,
    s: float = 0.5,
) -> np.ndarray:
    """Return [ex, ey, gamma_xy] in a curved-corner T6C element."""

    B, _ = transition6c_B_matrix(coords, xi, s, angle)
    u = np.asarray(element_u, dtype=float).reshape(12)
    return B @ u


def transition5_shape_functions(xi: float, s: float, angle: float) -> np.ndarray:
    """Return shape functions for a 2D trig-edge to linear-edge transition element."""

    x = float(xi)
    ss = float(s)
    psi = trig_angular_shape_functions(ss, angle).reshape(3)
    lin = np.array([1.0 - ss, ss], dtype=float)
    return np.array(
        [
            (1.0 - x) * psi[0],
            (1.0 - x) * psi[1],
            (1.0 - x) * psi[2],
            x * lin[0],
            x * lin[1],
        ],
        dtype=float,
    )


def transition5_shape_gradients(xi: float, s: float, angle: float) -> np.ndarray:
    """Return natural gradients as rows [d/dxi, d/ds] and columns nodes."""

    x = float(xi)
    ss = float(s)
    psi = trig_angular_shape_functions(ss, angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(ss, angle)
    lin = np.array([1.0 - ss, ss], dtype=float)
    dlin = np.array([-1.0, 1.0], dtype=float)
    return np.array(
        [
            [-psi[0], -psi[1], -psi[2], lin[0], lin[1]],
            [
                (1.0 - x) * dpsi[0],
                (1.0 - x) * dpsi[1],
                (1.0 - x) * dpsi[2],
                x * dlin[0],
                x * dlin[1],
            ],
        ],
        dtype=float,
    )


def transition5_B_matrix(
    coords: np.ndarray,
    xi: float,
    s: float,
    angle: float,
) -> tuple[np.ndarray, float]:
    """Return plane-stress B matrix and det(J) for the transition5 element."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (5, 2):
        raise ValueError("transition5 coordinates must have shape (5, 2)")
    dN_dnatural = transition5_shape_gradients(xi, s, angle)
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 1.0e-14:
        raise ValueError("transition5 element has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    B = np.zeros((3, 10), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def transition5_stiffness(
    coords: np.ndarray,
    D: np.ndarray,
    angle: float,
    thickness: float = 1.0,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the 10x10 stiffness matrix for a transition5 element."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    ke = np.zeros((10, 10), dtype=float)
    for xi, wx in zip(points, weights):
        for s, ws in zip(points, weights):
            B, detJ = transition5_B_matrix(coords, float(xi), float(s), angle)
            ke += thickness * wx * ws * detJ * (B.T @ D @ B)
    return ke


def transition5_strain(
    coords: np.ndarray,
    element_u: np.ndarray,
    angle: float,
    xi: float = 0.5,
    s: float = 0.5,
) -> np.ndarray:
    """Return [ex, ey, gamma_xy] in a transition5 element."""

    B, _ = transition5_B_matrix(coords, xi, s, angle)
    u = np.asarray(element_u, dtype=float).reshape(10)
    return B @ u


def transition6_shape_functions(xi: float, s: float, angle: float) -> np.ndarray:
    """Return shape functions for a 2D trig-edge to split-Q4 transition element."""

    x = float(xi)
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    lam = split_linear_basis(float(s))
    return np.array(
        [
            (1.0 - x) * psi[0],
            (1.0 - x) * psi[1],
            (1.0 - x) * psi[2],
            x * lam[0],
            x * lam[1],
            x * lam[2],
        ],
        dtype=float,
    )


def transition6_shape_gradients(xi: float, s: float, angle: float) -> np.ndarray:
    """Return natural gradients as rows [d/dxi, d/ds] and columns nodes."""

    x = float(xi)
    ss = float(s)
    psi = trig_angular_shape_functions(ss, angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(ss, angle)
    lam = split_linear_basis(ss)
    dlam = split_linear_basis_derivatives(ss)
    return np.array(
        [
            [-psi[0], -psi[1], -psi[2], lam[0], lam[1], lam[2]],
            [
                (1.0 - x) * dpsi[0],
                (1.0 - x) * dpsi[1],
                (1.0 - x) * dpsi[2],
                x * dlam[0],
                x * dlam[1],
                x * dlam[2],
            ],
        ],
        dtype=float,
    )


def transition6_B_matrix(
    coords: np.ndarray,
    xi: float,
    s: float,
    angle: float,
) -> tuple[np.ndarray, float]:
    """Return plane-stress B matrix and det(J) for the transition6 element."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (6, 2):
        raise ValueError("transition6 coordinates must have shape (6, 2)")
    dN_dnatural = transition6_shape_gradients(xi, s, angle)
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 1.0e-14:
        raise ValueError("transition6 element has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    B = np.zeros((3, 12), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def transition6_stiffness(
    coords: np.ndarray,
    D: np.ndarray,
    angle: float,
    thickness: float = 1.0,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the 12x12 stiffness matrix for a transition6 element."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    ke = np.zeros((12, 12), dtype=float)
    for xi, wx in zip(points, weights):
        for s0, s1 in ((0.0, 0.5), (0.5, 1.0)):
            for shat, ws in zip(points, weights):
                s = s0 + (s1 - s0) * shat
                B, detJ = transition6_B_matrix(coords, float(xi), float(s), angle)
                ke += thickness * wx * ws * (s1 - s0) * detJ * (B.T @ D @ B)
    return ke


def transition6_strain(
    coords: np.ndarray,
    element_u: np.ndarray,
    angle: float,
    xi: float = 0.5,
    s: float = 0.5,
) -> np.ndarray:
    """Return [ex, ey, gamma_xy] in a transition6 element."""

    B, _ = transition6_B_matrix(coords, xi, s, angle)
    u = np.asarray(element_u, dtype=float).reshape(12)
    return B @ u


def transition6r_shape_functions(xi: float, s: float, angle: float, s_mid: float) -> np.ndarray:
    """Return shape functions for a reduced transition6 element.

    The curved side uses a trigonometric basis whose middle node may be at
    an arbitrary angular position. The split-linear side uses the same
    middle natural coordinate, allowing a larger transition element to pass
    through a corner node.
    """

    x = float(xi)
    psi = trig_angular_shape_functions_at(float(s), angle, s_mid).reshape(3)
    lam = split_linear_basis_at(float(s), s_mid)
    return np.array(
        [
            (1.0 - x) * psi[0],
            (1.0 - x) * psi[1],
            (1.0 - x) * psi[2],
            x * lam[0],
            x * lam[1],
            x * lam[2],
        ],
        dtype=float,
    )


def transition6r_shape_gradients(xi: float, s: float, angle: float, s_mid: float) -> np.ndarray:
    """Return natural gradients as rows [d/dxi, d/ds] and columns nodes."""

    x = float(xi)
    ss = float(s)
    psi = trig_angular_shape_functions_at(ss, angle, s_mid).reshape(3)
    dpsi = trig_angular_shape_derivatives_at(ss, angle, s_mid)
    lam = split_linear_basis_at(ss, s_mid)
    dlam = split_linear_basis_derivatives_at(ss, s_mid)
    return np.array(
        [
            [-psi[0], -psi[1], -psi[2], lam[0], lam[1], lam[2]],
            [
                (1.0 - x) * dpsi[0],
                (1.0 - x) * dpsi[1],
                (1.0 - x) * dpsi[2],
                x * dlam[0],
                x * dlam[1],
                x * dlam[2],
            ],
        ],
        dtype=float,
    )


def transition6r_B_matrix(
    coords: np.ndarray,
    xi: float,
    s: float,
    angle: float,
    s_mid: float,
) -> tuple[np.ndarray, float]:
    """Return plane-stress B matrix and det(J) for the reduced transition6 element."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (6, 2):
        raise ValueError("transition6r coordinates must have shape (6, 2)")
    dN_dnatural = transition6r_shape_gradients(xi, s, angle, s_mid)
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 1.0e-14:
        raise ValueError("transition6r element has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    B = np.zeros((3, 12), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def transition6r_stiffness(
    coords: np.ndarray,
    D: np.ndarray,
    angle: float,
    s_mid: float,
    thickness: float = 1.0,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the 12x12 stiffness matrix for a reduced transition6 element."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    ke = np.zeros((12, 12), dtype=float)
    intervals = ((0.0, s_mid), (s_mid, 1.0))
    for xi, wx in zip(points, weights):
        for s0, s1 in intervals:
            for shat, ws in zip(points, weights):
                s = s0 + (s1 - s0) * shat
                B, detJ = transition6r_B_matrix(coords, float(xi), float(s), angle, s_mid)
                ke += thickness * wx * ws * (s1 - s0) * detJ * (B.T @ D @ B)
    return ke


def transition6r_strain(
    coords: np.ndarray,
    element_u: np.ndarray,
    angle: float,
    s_mid: float,
    xi: float = 0.5,
    s: float = 0.5,
) -> np.ndarray:
    """Return [ex, ey, gamma_xy] in a reduced transition6 element."""

    B, _ = transition6r_B_matrix(coords, xi, s, angle, s_mid)
    u = np.asarray(element_u, dtype=float).reshape(12)
    return B @ u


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
