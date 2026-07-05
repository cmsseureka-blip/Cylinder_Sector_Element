from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss


@dataclass(frozen=True)
class SectorGeometry:
    """Circular sector geometry defined by center, radius, and angle span."""

    center: tuple[float, float]
    radius: float
    theta_start: float
    theta_end: float

    @classmethod
    def from_nodes(
        cls,
        center: np.ndarray,
        arc_start: np.ndarray,
        arc_end: np.ndarray,
        *,
        radius_tolerance: float = 1e-10,
    ) -> "SectorGeometry":
        """Create sector geometry from center, arc-start, and arc-end nodes."""

        c = np.asarray(center, dtype=float).reshape(2)
        a = np.asarray(arc_start, dtype=float).reshape(2) - c
        b = np.asarray(arc_end, dtype=float).reshape(2) - c
        ra = float(np.linalg.norm(a))
        rb = float(np.linalg.norm(b))
        if ra <= 0.0 or rb <= 0.0:
            raise ValueError("arc nodes must not coincide with the center")
        if abs(ra - rb) > radius_tolerance * max(1.0, ra, rb):
            raise ValueError("arc nodes must have the same radius")

        theta_start = float(np.arctan2(a[1], a[0]))
        theta_end = float(np.arctan2(b[1], b[0]))
        while theta_end <= theta_start:
            theta_end += 2.0 * np.pi

        return cls(
            center=(float(c[0]), float(c[1])),
            radius=0.5 * (ra + rb),
            theta_start=theta_start,
            theta_end=theta_end,
        )

    @property
    def angle(self) -> float:
        return _angle_span(self.theta_start, self.theta_end)


@dataclass(frozen=True)
class AnnularSectorGeometry:
    """Annular circular sector geometry with nonzero inner radius."""

    center: tuple[float, float]
    inner_radius: float
    outer_radius: float
    theta_start: float
    theta_end: float

    def __post_init__(self) -> None:
        if self.inner_radius <= 0.0:
            raise ValueError("inner_radius must be positive")
        if self.outer_radius <= self.inner_radius:
            raise ValueError("outer_radius must be greater than inner_radius")
        _angle_span(self.theta_start, self.theta_end)

    @classmethod
    def from_nodes(
        cls,
        center: np.ndarray,
        inner_start: np.ndarray,
        outer_start: np.ndarray,
        outer_end: np.ndarray,
        inner_end: np.ndarray,
        *,
        radius_tolerance: float = 1e-10,
        angle_tolerance: float = 1e-10,
    ) -> "AnnularSectorGeometry":
        """Create annular sector geometry from nodes ordered 1-2-3-4."""

        c = np.asarray(center, dtype=float).reshape(2)
        vectors = [
            np.asarray(inner_start, dtype=float).reshape(2) - c,
            np.asarray(outer_start, dtype=float).reshape(2) - c,
            np.asarray(outer_end, dtype=float).reshape(2) - c,
            np.asarray(inner_end, dtype=float).reshape(2) - c,
        ]
        radii = [float(np.linalg.norm(v)) for v in vectors]
        if min(radii) <= 0.0:
            raise ValueError("annular sector nodes must not coincide with the center")

        inner_radius = 0.5 * (radii[0] + radii[3])
        outer_radius = 0.5 * (radii[1] + radii[2])
        if inner_radius <= 0.0 or outer_radius <= inner_radius:
            raise ValueError("invalid annular sector radii")
        if max(abs(radii[0] - inner_radius), abs(radii[3] - inner_radius)) > (
            radius_tolerance * max(1.0, inner_radius)
        ):
            raise ValueError("inner nodes must have the same radius")
        if max(abs(radii[1] - outer_radius), abs(radii[2] - outer_radius)) > (
            radius_tolerance * max(1.0, outer_radius)
        ):
            raise ValueError("outer nodes must have the same radius")

        angles = [float(np.arctan2(v[1], v[0])) for v in vectors]
        theta_start = _mean_angle(angles[0], angles[1])
        theta_end = _mean_angle(angles[3], angles[2])
        if _wrapped_abs_difference(angles[0], angles[1]) > angle_tolerance:
            raise ValueError("inner_start and outer_start must share an angle")
        if _wrapped_abs_difference(angles[3], angles[2]) > angle_tolerance:
            raise ValueError("inner_end and outer_end must share an angle")
        while theta_end <= theta_start:
            theta_end += 2.0 * np.pi

        return cls(
            center=(float(c[0]), float(c[1])),
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            theta_start=theta_start,
            theta_end=theta_end,
        )

    @property
    def angle(self) -> float:
        return _angle_span(self.theta_start, self.theta_end)

    @property
    def radial_width(self) -> float:
        return self.outer_radius - self.inner_radius


def sector_shape_functions(rho: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Return [N1, N2, N3] for normalized sector coordinates rho, eta."""

    r = np.asarray(rho, dtype=float)
    t = np.asarray(eta, dtype=float)
    return np.stack(
        [
            1.0 - r,
            r * (1.0 - t),
            r * t,
        ],
        axis=-1,
    )


def sector_shape_gradients(rho: float, eta: float) -> np.ndarray:
    """Return natural gradients as rows [d/drho, d/deta] and columns nodes."""

    return np.array(
        [
            [-1.0, 1.0 - eta, eta],
            [0.0, -rho, rho],
        ],
        dtype=float,
    )


def sector_physical_coordinates(
    rho: np.ndarray,
    eta: np.ndarray,
    geometry: SectorGeometry,
) -> np.ndarray:
    """Map normalized sector coordinates to Cartesian coordinates."""

    r = np.asarray(rho, dtype=float)
    t = np.asarray(eta, dtype=float)
    theta = geometry.theta_start + geometry.angle * t
    x = geometry.center[0] + geometry.radius * r * np.cos(theta)
    y = geometry.center[1] + geometry.radius * r * np.sin(theta)
    return np.stack([x, y], axis=-1)


def sector_jacobian_matrix(
    rho: float,
    eta: float,
    geometry: SectorGeometry,
) -> tuple[np.ndarray, float]:
    """Return dx/d(rho, eta) and det(J) for the circular sector mapping."""

    r = float(rho)
    if r <= 0.0:
        raise ValueError("rho must be positive for the sector Jacobian")
    theta = geometry.theta_start + geometry.angle * float(eta)
    radius = geometry.radius
    angle = geometry.angle
    J = np.array(
        [
            [radius * np.cos(theta), -radius * r * angle * np.sin(theta)],
            [radius * np.sin(theta), radius * r * angle * np.cos(theta)],
        ],
        dtype=float,
    )
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("sector mapping has non-positive Jacobian")
    return J, detJ


def sector_B_matrix(
    rho: float,
    eta: float,
    geometry: SectorGeometry,
) -> tuple[np.ndarray, float]:
    """Return strain-displacement matrix B and det(J) for the sector element."""

    J, detJ = sector_jacobian_matrix(rho, eta, geometry)
    dN_dnatural = sector_shape_gradients(float(rho), float(eta))
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((3, 6), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def sector_stiffness(
    geometry: SectorGeometry,
    D: np.ndarray,
    thickness: float = 1.0,
    quadrature_order: int = 3,
) -> np.ndarray:
    """Return the 6x6 stiffness matrix for the experimental sector element."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights

    ke = np.zeros((6, 6), dtype=float)
    for rho, wr in zip(points, weights):
        for eta, wt in zip(points, weights):
            B, detJ = sector_B_matrix(float(rho), float(eta), geometry)
            ke += thickness * wr * wt * detJ * (B.T @ D @ B)
    return ke


def sector_strain(
    rho: float,
    eta: float,
    geometry: SectorGeometry,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return engineering strain [ex, ey, gamma_xy] at a sector point."""

    B, _ = sector_B_matrix(rho, eta, geometry)
    u = np.asarray(element_u, dtype=float).reshape(6)
    return B @ u


def sector_area(geometry: SectorGeometry) -> float:
    """Return exact circular sector area."""

    return 0.5 * geometry.radius * geometry.radius * geometry.angle


def annular_sector_shape_functions(rho: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Return [N1, N2, N3, N4] for normalized annular sector coordinates."""

    r = np.asarray(rho, dtype=float)
    t = np.asarray(eta, dtype=float)
    return np.stack(
        [
            (1.0 - r) * (1.0 - t),
            r * (1.0 - t),
            r * t,
            (1.0 - r) * t,
        ],
        axis=-1,
    )


def annular_sector_shape_gradients(rho: float, eta: float) -> np.ndarray:
    """Return natural gradients as rows [d/drho, d/deta] and columns nodes."""

    r = float(rho)
    t = float(eta)
    return np.array(
        [
            [-(1.0 - t), 1.0 - t, t, -t],
            [-(1.0 - r), -r, r, 1.0 - r],
        ],
        dtype=float,
    )


def annular_sector_physical_coordinates(
    rho: np.ndarray,
    eta: np.ndarray,
    geometry: AnnularSectorGeometry,
) -> np.ndarray:
    """Map normalized annular sector coordinates to Cartesian coordinates."""

    r = geometry.inner_radius + geometry.radial_width * np.asarray(rho, dtype=float)
    t = np.asarray(eta, dtype=float)
    theta = geometry.theta_start + geometry.angle * t
    x = geometry.center[0] + r * np.cos(theta)
    y = geometry.center[1] + r * np.sin(theta)
    return np.stack([x, y], axis=-1)


def annular_sector_jacobian_matrix(
    rho: float,
    eta: float,
    geometry: AnnularSectorGeometry,
) -> tuple[np.ndarray, float]:
    """Return dx/d(rho, eta) and det(J) for annular sector mapping."""

    radius = geometry.inner_radius + geometry.radial_width * float(rho)
    theta = geometry.theta_start + geometry.angle * float(eta)
    dr = geometry.radial_width
    angle = geometry.angle
    J = np.array(
        [
            [dr * np.cos(theta), -radius * angle * np.sin(theta)],
            [dr * np.sin(theta), radius * angle * np.cos(theta)],
        ],
        dtype=float,
    )
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("annular sector mapping has non-positive Jacobian")
    return J, detJ


def annular_sector_B_matrix(
    rho: float,
    eta: float,
    geometry: AnnularSectorGeometry,
) -> tuple[np.ndarray, float]:
    """Return strain-displacement matrix B and det(J) for annular sector."""

    J, detJ = annular_sector_jacobian_matrix(rho, eta, geometry)
    dN_dnatural = annular_sector_shape_gradients(float(rho), float(eta))
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((3, 8), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def annular_sector_stiffness(
    geometry: AnnularSectorGeometry,
    D: np.ndarray,
    thickness: float = 1.0,
    quadrature_order: int = 3,
) -> np.ndarray:
    """Return the 8x8 stiffness matrix for the annular sector element."""

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights

    ke = np.zeros((8, 8), dtype=float)
    for rho, wr in zip(points, weights):
        for eta, wt in zip(points, weights):
            B, detJ = annular_sector_B_matrix(float(rho), float(eta), geometry)
            ke += thickness * wr * wt * detJ * (B.T @ D @ B)
    return ke


def annular_sector_strain(
    rho: float,
    eta: float,
    geometry: AnnularSectorGeometry,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return engineering strain [ex, ey, gamma_xy] at an annular sector point."""

    B, _ = annular_sector_B_matrix(rho, eta, geometry)
    u = np.asarray(element_u, dtype=float).reshape(8)
    return B @ u


def annular_sector_area(geometry: AnnularSectorGeometry) -> float:
    """Return exact annular circular sector area."""

    return 0.5 * (
        geometry.outer_radius * geometry.outer_radius
        - geometry.inner_radius * geometry.inner_radius
    ) * geometry.angle


@dataclass(frozen=True)
class AnnularSectorTrigGeometry:
    """Annular sector geometry for the 6-node trigonometric angular element."""

    center: tuple[float, float]
    inner_radius: float
    outer_radius: float
    theta_start: float
    theta_end: float

    def __post_init__(self) -> None:
        if self.inner_radius <= 0.0:
            raise ValueError("inner_radius must be positive")
        if self.outer_radius <= self.inner_radius:
            raise ValueError("outer_radius must be greater than inner_radius")
        _angle_span(self.theta_start, self.theta_end)

    @classmethod
    def from_nodes(
        cls,
        center: np.ndarray,
        nodes: np.ndarray,
        *,
        radius_tolerance: float = 1e-10,
        angle_tolerance: float = 1e-10,
    ) -> "AnnularSectorTrigGeometry":
        """Create geometry from nodes ordered by radial and angular product nodes."""

        c = np.asarray(center, dtype=float).reshape(2)
        xy = np.asarray(nodes, dtype=float)
        if xy.shape != (6, 2):
            raise ValueError("trig annular sector nodes must have shape (6, 2)")

        vectors = xy - c
        radii = np.linalg.norm(vectors, axis=1)
        if float(np.min(radii)) <= 0.0:
            raise ValueError("annular sector nodes must not coincide with the center")

        inner_ids = [0, 2, 4]
        outer_ids = [1, 3, 5]
        inner_radius = float(np.mean(radii[inner_ids]))
        outer_radius = float(np.mean(radii[outer_ids]))
        _check_close(radii[inner_ids], inner_radius, radius_tolerance, "inner radius")
        _check_close(radii[outer_ids], outer_radius, radius_tolerance, "outer radius")

        angles = np.arctan2(vectors[:, 1], vectors[:, 0])
        theta_start = _mean_angle(float(angles[0]), float(angles[1]))
        theta_mid = _mean_angle(float(angles[2]), float(angles[3]))
        theta_end = _mean_angle(float(angles[4]), float(angles[5]))
        while theta_mid <= theta_start:
            theta_mid += 2.0 * np.pi
        while theta_end <= theta_mid:
            theta_end += 2.0 * np.pi

        for idx in [0, 1]:
            if _wrapped_abs_difference(float(angles[idx]), theta_start) > angle_tolerance:
                raise ValueError("start-side nodes must share an angle")
        for idx in [2, 3]:
            if _wrapped_abs_difference(float(angles[idx]), theta_mid) > angle_tolerance:
                raise ValueError("mid-angle nodes must share an angle")
        for idx in [4, 5]:
            if _wrapped_abs_difference(float(angles[idx]), theta_end) > angle_tolerance:
                raise ValueError("end-side nodes must share an angle")

        expected_mid = theta_start + 0.5 * (theta_end - theta_start)
        if abs(theta_mid - expected_mid) > angle_tolerance * max(1.0, abs(expected_mid)):
            raise ValueError("mid-angle nodes must lie at the angular midpoint")

        return cls(
            center=(float(c[0]), float(c[1])),
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            theta_start=theta_start,
            theta_end=theta_end,
        )

    @property
    def angle(self) -> float:
        return _angle_span(self.theta_start, self.theta_end)


@dataclass(frozen=True)
class DiskSectorTrigGeometry:
    """Collapsed disk-sector geometry for a 4-node trigonometric element."""

    center: tuple[float, float]
    radius: float
    theta_start: float
    theta_end: float

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError("radius must be positive")
        _angle_span(self.theta_start, self.theta_end)

    @classmethod
    def from_nodes(
        cls,
        center: np.ndarray,
        nodes: np.ndarray,
        *,
        center_tolerance: float = 1e-10,
        radius_tolerance: float = 1e-10,
        angle_tolerance: float = 1e-10,
    ) -> "DiskSectorTrigGeometry":
        """Create geometry from nodes ordered center, arc-start, arc-mid, arc-end."""

        c = np.asarray(center, dtype=float).reshape(2)
        xy = np.asarray(nodes, dtype=float)
        if xy.shape != (4, 2):
            raise ValueError("trig disk-sector nodes must have shape (4, 2)")
        if float(np.linalg.norm(xy[0] - c)) > center_tolerance:
            raise ValueError("first node must coincide with the sector center")

        vectors = xy[1:] - c
        radii = np.linalg.norm(vectors, axis=1)
        if float(np.min(radii)) <= 0.0:
            raise ValueError("arc nodes must not coincide with the sector center")
        radius = float(np.mean(radii))
        _check_close(radii, radius, radius_tolerance, "arc radius")

        angles = np.arctan2(vectors[:, 1], vectors[:, 0])
        theta_start = float(angles[0])
        theta_mid = float(angles[1])
        theta_end = float(angles[2])
        while theta_mid <= theta_start:
            theta_mid += 2.0 * np.pi
        while theta_end <= theta_mid:
            theta_end += 2.0 * np.pi

        expected_mid = theta_start + 0.5 * (theta_end - theta_start)
        if abs(theta_mid - expected_mid) > angle_tolerance * max(1.0, abs(expected_mid)):
            raise ValueError("middle arc node must lie at the angular midpoint")

        return cls(
            center=(float(c[0]), float(c[1])),
            radius=radius,
            theta_start=theta_start,
            theta_end=theta_end,
        )

    @property
    def angle(self) -> float:
        return _angle_span(self.theta_start, self.theta_end)


def trig_angular_shape_functions(s: np.ndarray, angle: float) -> np.ndarray:
    """Return the three trigonometric angular basis functions.

    Paper link: Eq. (eq:trig_angular_basis). The implementation uses
    1-cos(x)=2 sin^2(x/2), so it is algebraically the same as the
    sine-only form in the paper and is less sensitive to cancellation.
    """

    s_array = np.asarray(s, dtype=float)
    a = 0.5 * float(angle)
    den_cos = _one_minus_cos_stable(a)
    den_sin = np.sin(a)
    if abs(den_cos) < 1e-14 or abs(den_sin) < 1e-14:
        raise ValueError("trigonometric angular basis is singular for this angle")
    alpha = float(angle) * (s_array - 0.5)
    one_minus_cos = _one_minus_cos_stable(alpha)
    sin_alpha = np.sin(alpha)
    psi1 = 0.5 * (one_minus_cos / den_cos - sin_alpha / den_sin)
    psi2 = 1.0 - one_minus_cos / den_cos
    psi3 = 0.5 * (one_minus_cos / den_cos + sin_alpha / den_sin)
    return np.stack([psi1, psi2, psi3], axis=-1)


def trig_angular_shape_derivatives(s: float, angle: float) -> np.ndarray:
    """Return derivatives dPsi/ds for Eq. (eq:trig_angular_basis)."""

    a = 0.5 * float(angle)
    den_cos = _one_minus_cos_stable(a)
    den_sin = np.sin(a)
    if abs(den_cos) < 1e-14 or abs(den_sin) < 1e-14:
        raise ValueError("trigonometric angular basis is singular for this angle")
    alpha = float(angle) * (float(s) - 0.5)
    scale = float(angle)
    return scale * np.array(
        [
            0.5 * (np.sin(alpha) / den_cos - np.cos(alpha) / den_sin),
            -np.sin(alpha) / den_cos,
            0.5 * (np.sin(alpha) / den_cos + np.cos(alpha) / den_sin),
        ],
        dtype=float,
    )


def disk_sector_trig_shape_functions(
    r: np.ndarray,
    s: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Return [h1, ..., h4] for the DS4 disk-sector element.

    Paper link: Eq. (eq:ds4_shape_functions).
    Node order: center, arc-start, arc-mid, arc-end.
    """

    rr = np.asarray(r, dtype=float)
    psi = trig_angular_shape_functions(s, angle)
    return np.stack(
        [
            1.0 - rr,
            rr * psi[..., 0],
            rr * psi[..., 1],
            rr * psi[..., 2],
        ],
        axis=-1,
    )


def disk_sector_trig_shape_gradients(r: float, s: float, angle: float) -> np.ndarray:
    """Return natural gradients of Eq. (eq:ds4_shape_functions).

    Rows are [d/dr, d/ds] and columns follow the DS4 node order.
    """

    rr = float(r)
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(float(s), angle)
    return np.array(
        [
            [-1.0, psi[0], psi[1], psi[2]],
            [0.0, rr * dpsi[0], rr * dpsi[1], rr * dpsi[2]],
        ],
        dtype=float,
    )


def disk_sector_trig_B_matrix(
    r: float,
    s: float,
    geometry: DiskSectorTrigGeometry,
    coords: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return the DS4 strain-displacement matrix B and det(J).

    Paper links: Eq. (eq:trig_plate_Bi_matrix) and Eq. (eq:ds4_jacobian).
    """

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (4, 2):
        raise ValueError("trig disk-sector coordinates must have shape (4, 2)")
    dN_dnatural = disk_sector_trig_shape_gradients(r, s, geometry.angle)
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("trig disk-sector mapping has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((3, 8), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def disk_sector_trig_stiffness(
    geometry: DiskSectorTrigGeometry,
    coords: np.ndarray,
    D: np.ndarray,
    thickness: float = 1.0,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the DS4 element stiffness matrix.

    Paper link: Eq. (eq:trig_plate_stiffness).
    """

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights

    ke = np.zeros((8, 8), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            B, detJ = disk_sector_trig_B_matrix(float(r), float(s), geometry, coords)
            ke += thickness * wr * ws * detJ * (B.T @ D @ B)
    return ke


def disk_sector_trig_strain(
    r: float,
    s: float,
    geometry: DiskSectorTrigGeometry,
    coords: np.ndarray,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return engineering strain [ex, ey, gamma_xy] in the DS4 element."""

    B, _ = disk_sector_trig_B_matrix(r, s, geometry, coords)
    u = np.asarray(element_u, dtype=float).reshape(8)
    return B @ u


def disk_sector_trig_area(geometry: DiskSectorTrigGeometry) -> float:
    """Return exact area of the collapsed disk sector."""

    return 0.5 * geometry.radius * geometry.radius * geometry.angle


def annular_sector_trig_shape_functions(
    r: np.ndarray,
    s: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Return [h1, ..., h6] for the AS6 annular-sector element.

    Paper links: Eq. (eq:as6_shape_product) and Eq. (eq:six_node_2d_ordering).
    Node order is (inner, outer) at start, mid, and end angles:
    [Ri-theta1, Ro-theta1, Ri-theta2, Ro-theta2, Ri-theta3, Ro-theta3].
    """

    rr = np.asarray(r, dtype=float)
    psi = trig_angular_shape_functions(s, angle)
    l_inner = 1.0 - rr
    l_outer = rr
    return np.stack(
        [
            l_inner * psi[..., 0],
            l_outer * psi[..., 0],
            l_inner * psi[..., 1],
            l_outer * psi[..., 1],
            l_inner * psi[..., 2],
            l_outer * psi[..., 2],
        ],
        axis=-1,
    )


def annular_sector_trig_shape_gradients(r: float, s: float, angle: float) -> np.ndarray:
    """Return natural gradients of Eq. (eq:as6_shape_product).

    Rows are [d/dr, d/ds] and columns follow the AS6 node order.
    """

    rr = float(r)
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(float(s), angle)
    gradients = np.zeros((2, 6), dtype=float)
    gradients[0] = np.array([-psi[0], psi[0], -psi[1], psi[1], -psi[2], psi[2]])
    gradients[1] = np.array(
        [
            (1.0 - rr) * dpsi[0],
            rr * dpsi[0],
            (1.0 - rr) * dpsi[1],
            rr * dpsi[1],
            (1.0 - rr) * dpsi[2],
            rr * dpsi[2],
        ],
        dtype=float,
    )
    return gradients


def annular_sector_trig_B_matrix(
    r: float,
    s: float,
    geometry: AnnularSectorTrigGeometry,
    coords: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return the AS6 strain-displacement matrix B and det(J).

    Paper links: Eq. (eq:trig_plate_Bi_matrix) and Eq. (eq:trig_plate_jacobian).
    """

    xy = np.asarray(coords, dtype=float)
    if xy.shape != (6, 2):
        raise ValueError("trig annular sector coordinates must have shape (6, 2)")
    dN_dnatural = annular_sector_trig_shape_gradients(r, s, geometry.angle)
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("trig annular sector mapping has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((3, 12), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def annular_sector_trig_stiffness(
    geometry: AnnularSectorTrigGeometry,
    coords: np.ndarray,
    D: np.ndarray,
    thickness: float = 1.0,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the AS6 element stiffness matrix.

    Paper link: Eq. (eq:trig_plate_stiffness).
    """

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights

    ke = np.zeros((12, 12), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            B, detJ = annular_sector_trig_B_matrix(float(r), float(s), geometry, coords)
            ke += thickness * wr * ws * detJ * (B.T @ D @ B)
    return ke


def annular_sector_trig_strain(
    r: float,
    s: float,
    geometry: AnnularSectorTrigGeometry,
    coords: np.ndarray,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return engineering strain [ex, ey, gamma_xy] in the trig sector element."""

    B, _ = annular_sector_trig_B_matrix(r, s, geometry, coords)
    u = np.asarray(element_u, dtype=float).reshape(12)
    return B @ u


def _angle_span(theta_start: float, theta_end: float) -> float:
    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("sector angle must not exceed 2*pi")
    return angle


def _one_minus_cos_stable(x: np.ndarray | float) -> np.ndarray | float:
    """Evaluate 1-cos(x) using a half-angle form to avoid cancellation."""

    value = 2.0 * np.sin(0.5 * np.asarray(x, dtype=float)) ** 2
    if np.isscalar(x):
        return float(value)
    return value


def _wrapped_abs_difference(theta_a: float, theta_b: float) -> float:
    diff = (float(theta_b) - float(theta_a) + np.pi) % (2.0 * np.pi) - np.pi
    return abs(diff)


def _mean_angle(theta_a: float, theta_b: float) -> float:
    return float(
        np.arctan2(
            np.sin(theta_a) + np.sin(theta_b),
            np.cos(theta_a) + np.cos(theta_b),
        )
    )


def _check_close(values: np.ndarray, target: float, tolerance: float, label: str) -> None:
    scale = max(1.0, abs(float(target)))
    if np.max(np.abs(np.asarray(values, dtype=float) - target)) > tolerance * scale:
        raise ValueError(f"{label} values are inconsistent")
