from __future__ import annotations

import numpy as np


def h8_shape_derivatives(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Return natural derivatives for an 8-node hexahedron."""

    signs = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    dN = np.empty((3, 8), dtype=float)
    for i, (sx, sy, sz) in enumerate(signs):
        dN[0, i] = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta)
        dN[1, i] = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta)
        dN[2, i] = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta)
    return dN


def h8_B_matrix(coords: np.ndarray, xi: float, eta: float, zeta: float) -> tuple[np.ndarray, float]:
    """Return 3D strain-displacement matrix B and det(J) for H8."""

    xyz = np.asarray(coords, dtype=float)
    if xyz.shape != (8, 3):
        raise ValueError("H8 coords must have shape (8, 3)")

    dN_dnatural = h8_shape_derivatives(xi, eta, zeta)
    J = dN_dnatural @ xyz
    detJ = float(np.linalg.det(J))
    if detJ <= 1e-14:
        raise ValueError("H8 element has non-positive Jacobian")

    dN_dxyz = np.linalg.solve(J, dN_dnatural)
    B = np.zeros((6, 24), dtype=float)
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


def h8_stiffness(coords: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Return the 24x24 stiffness matrix for a standard H8 element."""

    ke = np.zeros((24, 24), dtype=float)
    a = 1.0 / np.sqrt(3.0)
    for xi in (-a, a):
        for eta in (-a, a):
            for zeta in (-a, a):
                B, detJ = h8_B_matrix(coords, xi, eta, zeta)
                ke += detJ * (B.T @ D @ B)
    return ke


def h8_strain(
    coords: np.ndarray,
    element_u: np.ndarray,
    xi: float = 0.0,
    eta: float = 0.0,
    zeta: float = 0.0,
) -> np.ndarray:
    """Return [ex, ey, ez, gamma_xy, gamma_yz, gamma_zx] in an H8 element."""

    B, _ = h8_B_matrix(coords, xi, eta, zeta)
    u = np.asarray(element_u, dtype=float).reshape(24)
    return B @ u


def h8_volume(coords: np.ndarray) -> float:
    """Return H8 isoparametric volume by 2x2x2 Gauss integration."""

    volume = 0.0
    a = 1.0 / np.sqrt(3.0)
    for xi in (-a, a):
        for eta in (-a, a):
            for zeta in (-a, a):
                _, detJ = h8_B_matrix(coords, xi, eta, zeta)
                volume += detJ
    return float(volume)


def h20_shape_functions(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Return shape functions for a 20-node serendipity hexahedron."""

    N = np.empty(20, dtype=float)
    corner_signs = _corner_signs()
    for i, (sx, sy, sz) in enumerate(corner_signs):
        A = 1.0 + sx * xi
        B = 1.0 + sy * eta
        C = 1.0 + sz * zeta
        L = sx * xi + sy * eta + sz * zeta - 2.0
        N[i] = 0.125 * A * B * C * L

    N[8] = 0.25 * (1.0 - xi * xi) * (1.0 - eta) * (1.0 - zeta)
    N[9] = 0.25 * (1.0 + xi) * (1.0 - eta * eta) * (1.0 - zeta)
    N[10] = 0.25 * (1.0 - xi * xi) * (1.0 + eta) * (1.0 - zeta)
    N[11] = 0.25 * (1.0 - xi) * (1.0 - eta * eta) * (1.0 - zeta)
    N[12] = 0.25 * (1.0 - xi * xi) * (1.0 - eta) * (1.0 + zeta)
    N[13] = 0.25 * (1.0 + xi) * (1.0 - eta * eta) * (1.0 + zeta)
    N[14] = 0.25 * (1.0 - xi * xi) * (1.0 + eta) * (1.0 + zeta)
    N[15] = 0.25 * (1.0 - xi) * (1.0 - eta * eta) * (1.0 + zeta)
    N[16] = 0.25 * (1.0 - xi) * (1.0 - eta) * (1.0 - zeta * zeta)
    N[17] = 0.25 * (1.0 + xi) * (1.0 - eta) * (1.0 - zeta * zeta)
    N[18] = 0.25 * (1.0 + xi) * (1.0 + eta) * (1.0 - zeta * zeta)
    N[19] = 0.25 * (1.0 - xi) * (1.0 + eta) * (1.0 - zeta * zeta)
    return N


def h20_shape_derivatives(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Return natural derivatives for a 20-node serendipity hexahedron."""

    dN = np.zeros((3, 20), dtype=float)
    corner_signs = _corner_signs()
    for i, (sx, sy, sz) in enumerate(corner_signs):
        A = 1.0 + sx * xi
        B = 1.0 + sy * eta
        C = 1.0 + sz * zeta
        L = sx * xi + sy * eta + sz * zeta - 2.0
        dN[0, i] = 0.125 * sx * B * C * (L + A)
        dN[1, i] = 0.125 * sy * A * C * (L + B)
        dN[2, i] = 0.125 * sz * A * B * (L + C)

    _set_edge_xi(dN, 8, xi, eta, zeta, -1.0, -1.0)
    _set_edge_eta(dN, 9, xi, eta, zeta, 1.0, -1.0)
    _set_edge_xi(dN, 10, xi, eta, zeta, 1.0, -1.0)
    _set_edge_eta(dN, 11, xi, eta, zeta, -1.0, -1.0)
    _set_edge_xi(dN, 12, xi, eta, zeta, -1.0, 1.0)
    _set_edge_eta(dN, 13, xi, eta, zeta, 1.0, 1.0)
    _set_edge_xi(dN, 14, xi, eta, zeta, 1.0, 1.0)
    _set_edge_eta(dN, 15, xi, eta, zeta, -1.0, 1.0)
    _set_edge_zeta(dN, 16, xi, eta, zeta, -1.0, -1.0)
    _set_edge_zeta(dN, 17, xi, eta, zeta, 1.0, -1.0)
    _set_edge_zeta(dN, 18, xi, eta, zeta, 1.0, 1.0)
    _set_edge_zeta(dN, 19, xi, eta, zeta, -1.0, 1.0)
    return dN


def h20_B_matrix(coords: np.ndarray, xi: float, eta: float, zeta: float) -> tuple[np.ndarray, float]:
    """Return 3D strain-displacement matrix B and det(J) for H20."""

    xyz = np.asarray(coords, dtype=float)
    if xyz.shape != (20, 3):
        raise ValueError("H20 coords must have shape (20, 3)")

    dN_dnatural = h20_shape_derivatives(xi, eta, zeta)
    J = dN_dnatural @ xyz
    detJ = float(np.linalg.det(J))
    if detJ <= 1e-14:
        raise ValueError("H20 element has non-positive Jacobian")

    dN_dxyz = np.linalg.solve(J, dN_dnatural)
    B = np.zeros((6, 60), dtype=float)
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


def h20_stiffness(coords: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Return the 60x60 stiffness matrix for a standard H20 element."""

    ke = np.zeros((60, 60), dtype=float)
    points, weights = np.polynomial.legendre.leggauss(3)
    for xi, wx in zip(points, weights):
        for eta, wy in zip(points, weights):
            for zeta, wz in zip(points, weights):
                B, detJ = h20_B_matrix(coords, float(xi), float(eta), float(zeta))
                ke += wx * wy * wz * detJ * (B.T @ D @ B)
    return ke


def h20_strain(
    coords: np.ndarray,
    element_u: np.ndarray,
    xi: float = 0.0,
    eta: float = 0.0,
    zeta: float = 0.0,
) -> np.ndarray:
    """Return [ex, ey, ez, gamma_xy, gamma_yz, gamma_zx] in an H20 element."""

    B, _ = h20_B_matrix(coords, xi, eta, zeta)
    u = np.asarray(element_u, dtype=float).reshape(60)
    return B @ u


def h20_volume(coords: np.ndarray) -> float:
    """Return H20 isoparametric volume by 3x3x3 Gauss integration."""

    volume = 0.0
    points, weights = np.polynomial.legendre.leggauss(3)
    for xi, wx in zip(points, weights):
        for eta, wy in zip(points, weights):
            for zeta, wz in zip(points, weights):
                _, detJ = h20_B_matrix(coords, float(xi), float(eta), float(zeta))
                volume += wx * wy * wz * detJ
    return float(volume)


def _corner_signs() -> np.ndarray:
    return np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=float,
    )


def _set_edge_xi(
    dN: np.ndarray,
    index: int,
    xi: float,
    eta: float,
    zeta: float,
    eta_sign: float,
    zeta_sign: float,
) -> None:
    B = 1.0 + eta_sign * eta
    C = 1.0 + zeta_sign * zeta
    dN[0, index] = -0.5 * xi * B * C
    dN[1, index] = 0.25 * (1.0 - xi * xi) * eta_sign * C
    dN[2, index] = 0.25 * (1.0 - xi * xi) * B * zeta_sign


def _set_edge_eta(
    dN: np.ndarray,
    index: int,
    xi: float,
    eta: float,
    zeta: float,
    xi_sign: float,
    zeta_sign: float,
) -> None:
    A = 1.0 + xi_sign * xi
    C = 1.0 + zeta_sign * zeta
    dN[0, index] = 0.25 * xi_sign * (1.0 - eta * eta) * C
    dN[1, index] = -0.5 * eta * A * C
    dN[2, index] = 0.25 * A * (1.0 - eta * eta) * zeta_sign


def _set_edge_zeta(
    dN: np.ndarray,
    index: int,
    xi: float,
    eta: float,
    zeta: float,
    xi_sign: float,
    eta_sign: float,
) -> None:
    A = 1.0 + xi_sign * xi
    B = 1.0 + eta_sign * eta
    dN[0, index] = 0.25 * xi_sign * B * (1.0 - zeta * zeta)
    dN[1, index] = 0.25 * A * eta_sign * (1.0 - zeta * zeta)
    dN[2, index] = -0.5 * zeta * A * B
