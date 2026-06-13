from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

from .sector import trig_angular_shape_derivatives, trig_angular_shape_functions


@dataclass(frozen=True)
class SectorSolidGeometry:
    """Cylindrical sector solid whose inner edge collapses to the center axis."""

    center: tuple[float, float]
    radius: float
    theta_start: float
    theta_end: float
    z_bottom: float
    z_top: float

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError("radius must be positive")
        if self.z_top <= self.z_bottom:
            raise ValueError("z_top must be greater than z_bottom")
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
        z_tolerance: float = 1e-10,
    ) -> "SectorSolidGeometry":
        """Create geometry from nodes ordered bottom 1-3, top 4-6."""

        c = np.asarray(center, dtype=float).reshape(2)
        xyz = np.asarray(nodes, dtype=float)
        if xyz.shape != (6, 3):
            raise ValueError("sector solid nodes must have shape (6, 3)")

        center_ids = [0, 3]
        arc_ids = [1, 2, 4, 5]
        center_offsets = xyz[center_ids, :2] - c
        if np.max(np.linalg.norm(center_offsets, axis=1)) > center_tolerance:
            raise ValueError("center-axis nodes must coincide with the sector center")

        xy = xyz[:, :2] - c
        radii = np.linalg.norm(xy, axis=1)
        radius = float(np.mean(radii[arc_ids]))
        _check_close(radii[arc_ids], radius, radius_tolerance, "sector radius")

        angles = np.arctan2(xy[:, 1], xy[:, 0])
        theta_start = _mean_angles(angles[[1, 4]])
        theta_end = _mean_angles(angles[[2, 5]])
        for idx in [1, 4]:
            if _wrapped_abs_difference(float(angles[idx]), theta_start) > angle_tolerance:
                raise ValueError("start-side arc nodes must share an angle")
        for idx in [2, 5]:
            if _wrapped_abs_difference(float(angles[idx]), theta_end) > angle_tolerance:
                raise ValueError("end-side arc nodes must share an angle")
        while theta_end <= theta_start:
            theta_end += 2.0 * np.pi

        z_bottom = float(np.mean(xyz[:3, 2]))
        z_top = float(np.mean(xyz[3:, 2]))
        _check_close(xyz[:3, 2], z_bottom, z_tolerance, "bottom z")
        _check_close(xyz[3:, 2], z_top, z_tolerance, "top z")

        return cls(
            center=(float(c[0]), float(c[1])),
            radius=radius,
            theta_start=theta_start,
            theta_end=theta_end,
            z_bottom=z_bottom,
            z_top=z_top,
        )

    @property
    def angle(self) -> float:
        return _angle_span(self.theta_start, self.theta_end)

    @property
    def height(self) -> float:
        return self.z_top - self.z_bottom


@dataclass(frozen=True)
class AnnularSectorSolidGeometry:
    """Cylindrical annular sector solid with nonzero inner radius."""

    center: tuple[float, float]
    inner_radius: float
    outer_radius: float
    theta_start: float
    theta_end: float
    z_bottom: float
    z_top: float

    def __post_init__(self) -> None:
        if self.inner_radius <= 0.0:
            raise ValueError("inner_radius must be positive")
        if self.outer_radius <= self.inner_radius:
            raise ValueError("outer_radius must be greater than inner_radius")
        if self.z_top <= self.z_bottom:
            raise ValueError("z_top must be greater than z_bottom")
        _angle_span(self.theta_start, self.theta_end)

    @classmethod
    def from_nodes(
        cls,
        center: np.ndarray,
        nodes: np.ndarray,
        *,
        radius_tolerance: float = 1e-10,
        angle_tolerance: float = 1e-10,
        z_tolerance: float = 1e-10,
    ) -> "AnnularSectorSolidGeometry":
        """Create geometry from nodes ordered bottom 1-4, top 5-8."""

        c = np.asarray(center, dtype=float).reshape(2)
        xyz = np.asarray(nodes, dtype=float)
        if xyz.shape != (8, 3):
            raise ValueError("solid sector nodes must have shape (8, 3)")

        xy = xyz[:, :2] - c
        radii = np.linalg.norm(xy, axis=1)
        if np.min(radii) <= 0.0:
            raise ValueError("solid sector nodes must not coincide with the center")

        inner_radius = float(np.mean(radii[[0, 3, 4, 7]]))
        outer_radius = float(np.mean(radii[[1, 2, 5, 6]]))
        _check_close(radii[[0, 3, 4, 7]], inner_radius, radius_tolerance, "inner radius")
        _check_close(radii[[1, 2, 5, 6]], outer_radius, radius_tolerance, "outer radius")

        angles = np.arctan2(xy[:, 1], xy[:, 0])
        start_ids = [0, 1, 4, 5]
        end_ids = [3, 2, 7, 6]
        theta_start = _mean_angles(angles[start_ids])
        theta_end = _mean_angles(angles[end_ids])
        for idx in start_ids:
            if _wrapped_abs_difference(float(angles[idx]), theta_start) > angle_tolerance:
                raise ValueError("start-side nodes must share an angle")
        for idx in end_ids:
            if _wrapped_abs_difference(float(angles[idx]), theta_end) > angle_tolerance:
                raise ValueError("end-side nodes must share an angle")
        while theta_end <= theta_start:
            theta_end += 2.0 * np.pi

        z_bottom = float(np.mean(xyz[:4, 2]))
        z_top = float(np.mean(xyz[4:, 2]))
        _check_close(xyz[:4, 2], z_bottom, z_tolerance, "bottom z")
        _check_close(xyz[4:, 2], z_top, z_tolerance, "top z")

        return cls(
            center=(float(c[0]), float(c[1])),
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            theta_start=theta_start,
            theta_end=theta_end,
            z_bottom=z_bottom,
            z_top=z_top,
        )

    @property
    def angle(self) -> float:
        return _angle_span(self.theta_start, self.theta_end)

    @property
    def radial_width(self) -> float:
        return self.outer_radius - self.inner_radius

    @property
    def height(self) -> float:
        return self.z_top - self.z_bottom


@dataclass(frozen=True)
class AnnularSectorTrigSolidGeometry:
    """Annular sector geometry for the 12-node trigonometric angular solid."""

    center: tuple[float, float]
    inner_radius: float
    outer_radius: float
    theta_start: float
    theta_end: float
    z_bottom: float
    z_top: float

    def __post_init__(self) -> None:
        if self.inner_radius <= 0.0:
            raise ValueError("inner_radius must be positive")
        if self.outer_radius <= self.inner_radius:
            raise ValueError("outer_radius must be greater than inner_radius")
        if self.z_top <= self.z_bottom:
            raise ValueError("z_top must be greater than z_bottom")
        _angle_span(self.theta_start, self.theta_end)

    @classmethod
    def from_nodes(
        cls,
        center: np.ndarray,
        nodes: np.ndarray,
        *,
        radius_tolerance: float = 1e-10,
        angle_tolerance: float = 1e-10,
        z_tolerance: float = 1e-10,
    ) -> "AnnularSectorTrigSolidGeometry":
        """Create geometry from nodes ordered as bottom six then top six."""

        c = np.asarray(center, dtype=float).reshape(2)
        xyz = np.asarray(nodes, dtype=float)
        if xyz.shape != (12, 3):
            raise ValueError("trig solid sector nodes must have shape (12, 3)")

        xy = xyz[:, :2] - c
        radii = np.linalg.norm(xy, axis=1)
        if np.min(radii) <= 0.0:
            raise ValueError("trig solid sector nodes must not coincide with the center")

        inner_ids = [0, 2, 4, 6, 8, 10]
        outer_ids = [1, 3, 5, 7, 9, 11]
        inner_radius = float(np.mean(radii[inner_ids]))
        outer_radius = float(np.mean(radii[outer_ids]))
        _check_close(radii[inner_ids], inner_radius, radius_tolerance, "inner radius")
        _check_close(radii[outer_ids], outer_radius, radius_tolerance, "outer radius")

        angles = np.arctan2(xy[:, 1], xy[:, 0])
        start_ids = [0, 1, 6, 7]
        mid_ids = [2, 3, 8, 9]
        end_ids = [4, 5, 10, 11]
        theta_start = _mean_angles(angles[start_ids])
        theta_mid = _mean_angles(angles[mid_ids])
        theta_end = _mean_angles(angles[end_ids])
        while theta_mid <= theta_start:
            theta_mid += 2.0 * np.pi
        while theta_end <= theta_mid:
            theta_end += 2.0 * np.pi

        for idx in start_ids:
            if _wrapped_abs_difference(float(angles[idx]), theta_start) > angle_tolerance:
                raise ValueError("start-side nodes must share an angle")
        for idx in mid_ids:
            if _wrapped_abs_difference(float(angles[idx]), theta_mid) > angle_tolerance:
                raise ValueError("mid-angle nodes must share an angle")
        for idx in end_ids:
            if _wrapped_abs_difference(float(angles[idx]), theta_end) > angle_tolerance:
                raise ValueError("end-side nodes must share an angle")

        expected_mid = theta_start + 0.5 * (theta_end - theta_start)
        if abs(theta_mid - expected_mid) > angle_tolerance * max(1.0, abs(expected_mid)):
            raise ValueError("mid-angle nodes must lie at the angular midpoint")

        z_bottom = float(np.mean(xyz[:6, 2]))
        z_top = float(np.mean(xyz[6:, 2]))
        _check_close(xyz[:6, 2], z_bottom, z_tolerance, "bottom z")
        _check_close(xyz[6:, 2], z_top, z_tolerance, "top z")

        return cls(
            center=(float(c[0]), float(c[1])),
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            theta_start=theta_start,
            theta_end=theta_end,
            z_bottom=z_bottom,
            z_top=z_top,
        )

    @property
    def angle(self) -> float:
        return _angle_span(self.theta_start, self.theta_end)

    @property
    def height(self) -> float:
        return self.z_top - self.z_bottom


@dataclass(frozen=True)
class AnnularSectorTrig18SolidGeometry:
    """Annular sector geometry for the radial-quadratic trigonometric solid."""

    center: tuple[float, float]
    inner_radius: float
    mid_radius: float
    outer_radius: float
    theta_start: float
    theta_end: float
    z_bottom: float
    z_top: float

    def __post_init__(self) -> None:
        if self.inner_radius <= 0.0:
            raise ValueError("inner_radius must be positive")
        if self.mid_radius <= self.inner_radius:
            raise ValueError("mid_radius must be greater than inner_radius")
        if self.outer_radius <= self.mid_radius:
            raise ValueError("outer_radius must be greater than mid_radius")
        if self.z_top <= self.z_bottom:
            raise ValueError("z_top must be greater than z_bottom")
        _angle_span(self.theta_start, self.theta_end)

    @classmethod
    def from_nodes(
        cls,
        center: np.ndarray,
        nodes: np.ndarray,
        *,
        radius_tolerance: float = 1e-10,
        angle_tolerance: float = 1e-10,
        z_tolerance: float = 1e-10,
    ) -> "AnnularSectorTrig18SolidGeometry":
        """Create geometry from nodes ordered as bottom nine then top nine."""

        c = np.asarray(center, dtype=float).reshape(2)
        xyz = np.asarray(nodes, dtype=float)
        if xyz.shape != (18, 3):
            raise ValueError("trig18 solid sector nodes must have shape (18, 3)")

        def lid(radial_id: int, angular_id: int, axial_id: int) -> int:
            return 9 * axial_id + 3 * angular_id + radial_id

        xy = xyz[:, :2] - c
        radii = np.linalg.norm(xy, axis=1)
        if np.min(radii) <= 0.0:
            raise ValueError("trig18 solid sector nodes must not coincide with the center")

        inner_ids = [lid(0, b, k) for k in (0, 1) for b in range(3)]
        mid_ids = [lid(1, b, k) for k in (0, 1) for b in range(3)]
        outer_ids = [lid(2, b, k) for k in (0, 1) for b in range(3)]
        inner_radius = float(np.mean(radii[inner_ids]))
        mid_radius = float(np.mean(radii[mid_ids]))
        outer_radius = float(np.mean(radii[outer_ids]))
        _check_close(radii[inner_ids], inner_radius, radius_tolerance, "inner radius")
        _check_close(radii[mid_ids], mid_radius, radius_tolerance, "mid radius")
        _check_close(radii[outer_ids], outer_radius, radius_tolerance, "outer radius")

        expected_mid_radius = 0.5 * (inner_radius + outer_radius)
        if abs(mid_radius - expected_mid_radius) > radius_tolerance * max(1.0, expected_mid_radius):
            raise ValueError("mid-radius nodes must lie at the radial midpoint")

        angles = np.arctan2(xy[:, 1], xy[:, 0])
        angular_ids = [[lid(a, b, k) for k in (0, 1) for a in range(3)] for b in range(3)]
        theta_start = _mean_angles(angles[angular_ids[0]])
        theta_mid = _mean_angles(angles[angular_ids[1]])
        theta_end = _mean_angles(angles[angular_ids[2]])
        while theta_mid <= theta_start:
            theta_mid += 2.0 * np.pi
        while theta_end <= theta_mid:
            theta_end += 2.0 * np.pi

        for idx in angular_ids[0]:
            if _wrapped_abs_difference(float(angles[idx]), theta_start) > angle_tolerance:
                raise ValueError("start-side nodes must share an angle")
        for idx in angular_ids[1]:
            if _wrapped_abs_difference(float(angles[idx]), theta_mid) > angle_tolerance:
                raise ValueError("mid-angle nodes must share an angle")
        for idx in angular_ids[2]:
            if _wrapped_abs_difference(float(angles[idx]), theta_end) > angle_tolerance:
                raise ValueError("end-side nodes must share an angle")

        expected_mid = theta_start + 0.5 * (theta_end - theta_start)
        if abs(theta_mid - expected_mid) > angle_tolerance * max(1.0, abs(expected_mid)):
            raise ValueError("mid-angle nodes must lie at the angular midpoint")

        z_bottom = float(np.mean(xyz[:9, 2]))
        z_top = float(np.mean(xyz[9:, 2]))
        _check_close(xyz[:9, 2], z_bottom, z_tolerance, "bottom z")
        _check_close(xyz[9:, 2], z_top, z_tolerance, "top z")

        return cls(
            center=(float(c[0]), float(c[1])),
            inner_radius=inner_radius,
            mid_radius=mid_radius,
            outer_radius=outer_radius,
            theta_start=theta_start,
            theta_end=theta_end,
            z_bottom=z_bottom,
            z_top=z_top,
        )

    @property
    def angle(self) -> float:
        return _angle_span(self.theta_start, self.theta_end)

    @property
    def height(self) -> float:
        return self.z_top - self.z_bottom


@dataclass(frozen=True)
class HomotheticEllipticSectorTrigSolidGeometry:
    """Elliptic annular sector geometry for the 12-node trigonometric solid."""

    center: tuple[float, float]
    inner_a: float
    inner_b: float
    outer_a: float
    outer_b: float
    theta_start: float
    theta_end: float
    z_bottom: float
    z_top: float

    def __post_init__(self) -> None:
        if self.inner_a <= 0.0 or self.inner_b <= 0.0:
            raise ValueError("inner semi-axes must be positive")
        if self.outer_a <= self.inner_a:
            raise ValueError("outer_a must be greater than inner_a")
        if self.outer_b <= self.inner_b:
            raise ValueError("outer_b must be greater than inner_b")
        if self.z_top <= self.z_bottom:
            raise ValueError("z_top must be greater than z_bottom")
        _angle_span(self.theta_start, self.theta_end)

    @classmethod
    def from_nodes(
        cls,
        center: np.ndarray,
        nodes: np.ndarray,
        *,
        axis_ratio: float,
        radius_tolerance: float = 1e-10,
        angle_tolerance: float = 1e-10,
        z_tolerance: float = 1e-10,
    ) -> "HomotheticEllipticSectorTrigSolidGeometry":
        """Create geometry from nodes for a homothetic ellipse with b/a=axis_ratio."""

        if axis_ratio <= 0.0:
            raise ValueError("axis_ratio must be positive")
        c = np.asarray(center, dtype=float).reshape(2)
        xyz = np.asarray(nodes, dtype=float)
        if xyz.shape != (12, 3):
            raise ValueError("elliptic trig solid sector nodes must have shape (12, 3)")

        scaled = xyz[:, :2] - c
        scaled[:, 1] /= axis_ratio
        semi_a = np.linalg.norm(scaled, axis=1)
        if np.min(semi_a) <= 0.0:
            raise ValueError("elliptic sector nodes must not coincide with the center")

        inner_ids = [0, 2, 4, 6, 8, 10]
        outer_ids = [1, 3, 5, 7, 9, 11]
        inner_a = float(np.mean(semi_a[inner_ids]))
        outer_a = float(np.mean(semi_a[outer_ids]))
        _check_close(semi_a[inner_ids], inner_a, radius_tolerance, "inner semi-axis a")
        _check_close(semi_a[outer_ids], outer_a, radius_tolerance, "outer semi-axis a")

        angles = np.arctan2(scaled[:, 1], scaled[:, 0])
        start_ids = [0, 1, 6, 7]
        mid_ids = [2, 3, 8, 9]
        end_ids = [4, 5, 10, 11]
        theta_start = _mean_angles(angles[start_ids])
        theta_mid = _mean_angles(angles[mid_ids])
        theta_end = _mean_angles(angles[end_ids])
        while theta_mid <= theta_start:
            theta_mid += 2.0 * np.pi
        while theta_end <= theta_mid:
            theta_end += 2.0 * np.pi

        for idx in start_ids:
            if _wrapped_abs_difference(float(angles[idx]), theta_start) > angle_tolerance:
                raise ValueError("start-side nodes must share an elliptic angle")
        for idx in mid_ids:
            if _wrapped_abs_difference(float(angles[idx]), theta_mid) > angle_tolerance:
                raise ValueError("mid-angle nodes must share an elliptic angle")
        for idx in end_ids:
            if _wrapped_abs_difference(float(angles[idx]), theta_end) > angle_tolerance:
                raise ValueError("end-side nodes must share an elliptic angle")

        expected_mid = theta_start + 0.5 * (theta_end - theta_start)
        if abs(theta_mid - expected_mid) > angle_tolerance * max(1.0, abs(expected_mid)):
            raise ValueError("mid-angle nodes must lie at the angular midpoint")

        z_bottom = float(np.mean(xyz[:6, 2]))
        z_top = float(np.mean(xyz[6:, 2]))
        _check_close(xyz[:6, 2], z_bottom, z_tolerance, "bottom z")
        _check_close(xyz[6:, 2], z_top, z_tolerance, "top z")

        return cls(
            center=(float(c[0]), float(c[1])),
            inner_a=inner_a,
            inner_b=axis_ratio * inner_a,
            outer_a=outer_a,
            outer_b=axis_ratio * outer_a,
            theta_start=theta_start,
            theta_end=theta_end,
            z_bottom=z_bottom,
            z_top=z_top,
        )

    @property
    def angle(self) -> float:
        return _angle_span(self.theta_start, self.theta_end)

    @property
    def height(self) -> float:
        return self.z_top - self.z_bottom

    @property
    def a_width(self) -> float:
        return self.outer_a - self.inner_a

    @property
    def b_width(self) -> float:
        return self.outer_b - self.inner_b


def sector_solid_shape_functions(
    rho: np.ndarray,
    eta: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Return [N1, ..., N6] for a cylindrical sector solid."""

    r = np.asarray(rho, dtype=float)
    t = np.asarray(eta, dtype=float)
    z = np.asarray(zeta, dtype=float)
    n2 = np.stack(
        [
            1.0 - r,
            r * (1.0 - t),
            r * t,
        ],
        axis=-1,
    )
    return np.concatenate([(1.0 - z)[..., None] * n2, z[..., None] * n2], axis=-1)


def sector_solid_shape_gradients(
    rho: float,
    eta: float,
    zeta: float,
) -> np.ndarray:
    """Return natural gradients as rows [rho, eta, zeta] and columns nodes."""

    r = float(rho)
    t = float(eta)
    z = float(zeta)
    n2 = np.array([1.0 - r, r * (1.0 - t), r * t], dtype=float)
    dn2_dr = np.array([-1.0, 1.0 - t, t], dtype=float)
    dn2_dt = np.array([0.0, -r, r], dtype=float)

    gradients = np.zeros((3, 6), dtype=float)
    gradients[0, :3] = (1.0 - z) * dn2_dr
    gradients[0, 3:] = z * dn2_dr
    gradients[1, :3] = (1.0 - z) * dn2_dt
    gradients[1, 3:] = z * dn2_dt
    gradients[2, :3] = -n2
    gradients[2, 3:] = n2
    return gradients


def sector_solid_physical_coordinates(
    rho: np.ndarray,
    eta: np.ndarray,
    zeta: np.ndarray,
    geometry: SectorSolidGeometry,
) -> np.ndarray:
    """Map normalized sector-solid coordinates to Cartesian coordinates."""

    radius = geometry.radius * np.asarray(rho, dtype=float)
    theta = geometry.theta_start + geometry.angle * np.asarray(eta, dtype=float)
    z = geometry.z_bottom + geometry.height * np.asarray(zeta, dtype=float)
    x = geometry.center[0] + radius * np.cos(theta)
    y = geometry.center[1] + radius * np.sin(theta)
    return np.stack([x, y, z], axis=-1)


def sector_solid_jacobian_matrix(
    rho: float,
    eta: float,
    zeta: float,
    geometry: SectorSolidGeometry,
) -> tuple[np.ndarray, float]:
    """Return dx/d(rho, eta, zeta) and det(J) for a sector solid."""

    del zeta
    r = float(rho)
    if r <= 0.0:
        raise ValueError("rho must be positive for the sector solid Jacobian")
    theta = geometry.theta_start + geometry.angle * float(eta)
    radius = geometry.radius
    angle = geometry.angle
    height = geometry.height
    J = np.array(
        [
            [radius * np.cos(theta), -radius * r * angle * np.sin(theta), 0.0],
            [radius * np.sin(theta), radius * r * angle * np.cos(theta), 0.0],
            [0.0, 0.0, height],
        ],
        dtype=float,
    )
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("sector solid mapping has non-positive Jacobian")
    return J, detJ


def sector_solid_B_matrix(
    rho: float,
    eta: float,
    zeta: float,
    geometry: SectorSolidGeometry,
) -> tuple[np.ndarray, float]:
    """Return 3D strain-displacement matrix B and det(J)."""

    J, detJ = sector_solid_jacobian_matrix(rho, eta, zeta, geometry)
    dN_dnatural = sector_solid_shape_gradients(rho, eta, zeta)
    dN_dxyz = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((6, 18), dtype=float)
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


def sector_solid_stiffness(
    geometry: SectorSolidGeometry,
    D: np.ndarray,
    quadrature_order: int = 3,
) -> np.ndarray:
    """Return the 18x18 stiffness matrix for a cylindrical sector solid."""

    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights

    ke = np.zeros((18, 18), dtype=float)
    for rho, wr in zip(points, weights):
        for eta, wt in zip(points, weights):
            for zeta, wz in zip(points, weights):
                B, detJ = sector_solid_B_matrix(float(rho), float(eta), float(zeta), geometry)
                ke += wr * wt * wz * detJ * (B.T @ D @ B)
    return ke


def sector_solid_strain(
    rho: float,
    eta: float,
    zeta: float,
    geometry: SectorSolidGeometry,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return [ex, ey, ez, gamma_xy, gamma_yz, gamma_zx]."""

    B, _ = sector_solid_B_matrix(rho, eta, zeta, geometry)
    u = np.asarray(element_u, dtype=float).reshape(18)
    return B @ u


def sector_solid_volume(geometry: SectorSolidGeometry) -> float:
    """Return exact cylindrical sector volume."""

    return 0.5 * geometry.radius * geometry.radius * geometry.angle * geometry.height


def annular_sector_solid_shape_functions(
    rho: np.ndarray,
    eta: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Return [N1, ..., N8] for normalized solid sector coordinates."""

    r = np.asarray(rho, dtype=float)
    t = np.asarray(eta, dtype=float)
    z = np.asarray(zeta, dtype=float)
    n2 = np.stack(
        [
            (1.0 - r) * (1.0 - t),
            r * (1.0 - t),
            r * t,
            (1.0 - r) * t,
        ],
        axis=-1,
    )
    return np.concatenate([(1.0 - z)[..., None] * n2, z[..., None] * n2], axis=-1)


def annular_sector_solid_shape_gradients(
    rho: float,
    eta: float,
    zeta: float,
) -> np.ndarray:
    """Return natural gradients as rows [rho, eta, zeta] and columns nodes."""

    r = float(rho)
    t = float(eta)
    z = float(zeta)
    n2 = np.array(
        [
            (1.0 - r) * (1.0 - t),
            r * (1.0 - t),
            r * t,
            (1.0 - r) * t,
        ],
        dtype=float,
    )
    dn2_dr = np.array([-(1.0 - t), 1.0 - t, t, -t], dtype=float)
    dn2_dt = np.array([-(1.0 - r), -r, r, 1.0 - r], dtype=float)

    gradients = np.zeros((3, 8), dtype=float)
    gradients[0, :4] = (1.0 - z) * dn2_dr
    gradients[0, 4:] = z * dn2_dr
    gradients[1, :4] = (1.0 - z) * dn2_dt
    gradients[1, 4:] = z * dn2_dt
    gradients[2, :4] = -n2
    gradients[2, 4:] = n2
    return gradients


def annular_sector_solid_physical_coordinates(
    rho: np.ndarray,
    eta: np.ndarray,
    zeta: np.ndarray,
    geometry: AnnularSectorSolidGeometry,
) -> np.ndarray:
    """Map normalized solid sector coordinates to Cartesian coordinates."""

    radius = geometry.inner_radius + geometry.radial_width * np.asarray(rho, dtype=float)
    theta = geometry.theta_start + geometry.angle * np.asarray(eta, dtype=float)
    z = geometry.z_bottom + geometry.height * np.asarray(zeta, dtype=float)
    x = geometry.center[0] + radius * np.cos(theta)
    y = geometry.center[1] + radius * np.sin(theta)
    return np.stack([x, y, z], axis=-1)


def annular_sector_solid_jacobian_matrix(
    rho: float,
    eta: float,
    zeta: float,
    geometry: AnnularSectorSolidGeometry,
) -> tuple[np.ndarray, float]:
    """Return dx/d(rho, eta, zeta) and det(J)."""

    del zeta
    radius = geometry.inner_radius + geometry.radial_width * float(rho)
    theta = geometry.theta_start + geometry.angle * float(eta)
    dr = geometry.radial_width
    angle = geometry.angle
    height = geometry.height
    J = np.array(
        [
            [dr * np.cos(theta), -radius * angle * np.sin(theta), 0.0],
            [dr * np.sin(theta), radius * angle * np.cos(theta), 0.0],
            [0.0, 0.0, height],
        ],
        dtype=float,
    )
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("solid sector mapping has non-positive Jacobian")
    return J, detJ


def annular_sector_solid_B_matrix(
    rho: float,
    eta: float,
    zeta: float,
    geometry: AnnularSectorSolidGeometry,
) -> tuple[np.ndarray, float]:
    """Return 3D strain-displacement matrix B and det(J)."""

    J, detJ = annular_sector_solid_jacobian_matrix(rho, eta, zeta, geometry)
    dN_dnatural = annular_sector_solid_shape_gradients(rho, eta, zeta)
    dN_dxyz = np.linalg.solve(J.T, dN_dnatural)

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


def annular_sector_solid_stiffness(
    geometry: AnnularSectorSolidGeometry,
    D: np.ndarray,
    quadrature_order: int = 3,
) -> np.ndarray:
    """Return the 24x24 stiffness matrix for the solid sector element."""

    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights

    ke = np.zeros((24, 24), dtype=float)
    for rho, wr in zip(points, weights):
        for eta, wt in zip(points, weights):
            for zeta, wz in zip(points, weights):
                B, detJ = annular_sector_solid_B_matrix(
                    float(rho), float(eta), float(zeta), geometry
                )
                ke += wr * wt * wz * detJ * (B.T @ D @ B)
    return ke


def annular_sector_solid_strain(
    rho: float,
    eta: float,
    zeta: float,
    geometry: AnnularSectorSolidGeometry,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return [ex, ey, ez, gamma_xy, gamma_yz, gamma_zx]."""

    B, _ = annular_sector_solid_B_matrix(rho, eta, zeta, geometry)
    u = np.asarray(element_u, dtype=float).reshape(24)
    return B @ u


def annular_sector_solid_volume(geometry: AnnularSectorSolidGeometry) -> float:
    """Return exact cylindrical annular sector volume."""

    return (
        0.5
        * (geometry.outer_radius * geometry.outer_radius - geometry.inner_radius * geometry.inner_radius)
        * geometry.angle
        * geometry.height
    )


def annular_sector_trig_solid_shape_functions(
    r: np.ndarray,
    s: np.ndarray,
    t: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Return [N1, ..., N12] for the trigonometric annular sector solid."""

    rr = np.asarray(r, dtype=float)
    tt = np.asarray(t, dtype=float)
    psi = trig_angular_shape_functions(s, angle)
    l_inner = 1.0 - rr
    l_outer = rr
    n2 = np.stack(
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
    return np.concatenate([(1.0 - tt)[..., None] * n2, tt[..., None] * n2], axis=-1)


def annular_sector_trig_solid_shape_gradients(
    r: float,
    s: float,
    t: float,
    angle: float,
) -> np.ndarray:
    """Return natural gradients as rows [d/dr, d/ds, d/dt] and columns nodes."""

    rr = float(r)
    tt = float(t)
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(float(s), angle)
    n2 = np.array(
        [
            (1.0 - rr) * psi[0],
            rr * psi[0],
            (1.0 - rr) * psi[1],
            rr * psi[1],
            (1.0 - rr) * psi[2],
            rr * psi[2],
        ],
        dtype=float,
    )
    dn2_dr = np.array([-psi[0], psi[0], -psi[1], psi[1], -psi[2], psi[2]], dtype=float)
    dn2_ds = np.array(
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

    gradients = np.zeros((3, 12), dtype=float)
    gradients[0, :6] = (1.0 - tt) * dn2_dr
    gradients[0, 6:] = tt * dn2_dr
    gradients[1, :6] = (1.0 - tt) * dn2_ds
    gradients[1, 6:] = tt * dn2_ds
    gradients[2, :6] = -n2
    gradients[2, 6:] = n2
    return gradients


def annular_sector_trig_solid_B_matrix(
    r: float,
    s: float,
    t: float,
    geometry: AnnularSectorTrigSolidGeometry,
    coords: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return 3D strain-displacement matrix B and det(J) for the trig solid."""

    xyz = np.asarray(coords, dtype=float)
    if xyz.shape != (12, 3):
        raise ValueError("trig solid sector coordinates must have shape (12, 3)")
    dN_dnatural = annular_sector_trig_solid_shape_gradients(r, s, t, geometry.angle)
    J = xyz.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("trig solid sector mapping has non-positive Jacobian")
    dN_dxyz = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((6, 36), dtype=float)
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


def annular_sector_trig_solid_stiffness(
    geometry: AnnularSectorTrigSolidGeometry,
    coords: np.ndarray,
    D: np.ndarray,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the 36x36 stiffness matrix for the 12-node trig solid element."""

    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights

    ke = np.zeros((36, 36), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            for t, wt in zip(points, weights):
                B, detJ = annular_sector_trig_solid_B_matrix(
                    float(r), float(s), float(t), geometry, coords
                )
                ke += wr * ws * wt * detJ * (B.T @ D @ B)
    return ke


def annular_sector_trig_solid_strain(
    r: float,
    s: float,
    t: float,
    geometry: AnnularSectorTrigSolidGeometry,
    coords: np.ndarray,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return [ex, ey, ez, gamma_xy, gamma_yz, gamma_zx] in the trig solid."""

    B, _ = annular_sector_trig_solid_B_matrix(r, s, t, geometry, coords)
    u = np.asarray(element_u, dtype=float).reshape(36)
    return B @ u


def quadratic_radial_shape_functions(r: np.ndarray) -> np.ndarray:
    """Return quadratic radial Lagrange functions at r=0, 1/2, 1."""

    rr = np.asarray(r, dtype=float)
    return np.stack(
        [
            2.0 * (rr - 0.5) * (rr - 1.0),
            4.0 * rr * (1.0 - rr),
            2.0 * rr * (rr - 0.5),
        ],
        axis=-1,
    )


def quadratic_radial_shape_derivatives(r: float) -> np.ndarray:
    """Return dL/dr for the quadratic radial Lagrange functions."""

    rr = float(r)
    return np.array([4.0 * rr - 3.0, 4.0 - 8.0 * rr, 4.0 * rr - 1.0], dtype=float)


def annular_sector_trig18_solid_shape_functions(
    r: np.ndarray,
    s: np.ndarray,
    t: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Return [N1, ..., N18] for the radial-quadratic trig annular sector solid."""

    tt = np.asarray(t, dtype=float)
    radial = quadratic_radial_shape_functions(r)
    psi = trig_angular_shape_functions(s, angle)
    n2 = np.stack(
        [radial[..., a] * psi[..., b] for b in range(3) for a in range(3)],
        axis=-1,
    )
    return np.concatenate([(1.0 - tt)[..., None] * n2, tt[..., None] * n2], axis=-1)


def annular_sector_trig18_solid_shape_gradients(
    r: float,
    s: float,
    t: float,
    angle: float,
) -> np.ndarray:
    """Return natural gradients as rows [d/dr, d/ds, d/dt] and columns nodes."""

    tt = float(t)
    radial = quadratic_radial_shape_functions(float(r)).reshape(3)
    dradial = quadratic_radial_shape_derivatives(float(r))
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(float(s), angle)
    n2 = np.array([radial[a] * psi[b] for b in range(3) for a in range(3)], dtype=float)
    dn2_dr = np.array([dradial[a] * psi[b] for b in range(3) for a in range(3)], dtype=float)
    dn2_ds = np.array([radial[a] * dpsi[b] for b in range(3) for a in range(3)], dtype=float)

    gradients = np.zeros((3, 18), dtype=float)
    gradients[0, :9] = (1.0 - tt) * dn2_dr
    gradients[0, 9:] = tt * dn2_dr
    gradients[1, :9] = (1.0 - tt) * dn2_ds
    gradients[1, 9:] = tt * dn2_ds
    gradients[2, :9] = -n2
    gradients[2, 9:] = n2
    return gradients


def annular_sector_trig18_solid_B_matrix(
    r: float,
    s: float,
    t: float,
    geometry: AnnularSectorTrig18SolidGeometry,
    coords: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return 3D strain-displacement matrix B and det(J) for the trig18 solid."""

    xyz = np.asarray(coords, dtype=float)
    if xyz.shape != (18, 3):
        raise ValueError("trig18 solid sector coordinates must have shape (18, 3)")
    dN_dnatural = annular_sector_trig18_solid_shape_gradients(r, s, t, geometry.angle)
    J = xyz.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("trig18 solid sector mapping has non-positive Jacobian")
    dN_dxyz = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((6, 54), dtype=float)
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


def annular_sector_trig18_solid_stiffness(
    geometry: AnnularSectorTrig18SolidGeometry,
    coords: np.ndarray,
    D: np.ndarray,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the 54x54 stiffness matrix for the 18-node trig solid element."""

    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights

    ke = np.zeros((54, 54), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            for t, wt in zip(points, weights):
                B, detJ = annular_sector_trig18_solid_B_matrix(
                    float(r), float(s), float(t), geometry, coords
                )
                ke += wr * ws * wt * detJ * (B.T @ D @ B)
    return ke


def annular_sector_trig18_solid_strain(
    r: float,
    s: float,
    t: float,
    geometry: AnnularSectorTrig18SolidGeometry,
    coords: np.ndarray,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return [ex, ey, ez, gamma_xy, gamma_yz, gamma_zx] in the trig18 solid."""

    B, _ = annular_sector_trig18_solid_B_matrix(r, s, t, geometry, coords)
    u = np.asarray(element_u, dtype=float).reshape(54)
    return B @ u


def homothetic_elliptic_sector_trig_solid_physical_coordinates(
    r: np.ndarray,
    s: np.ndarray,
    t: np.ndarray,
    geometry: HomotheticEllipticSectorTrigSolidGeometry,
) -> np.ndarray:
    """Map normalized coordinates to a homothetic elliptic sector solid."""

    a = geometry.inner_a + geometry.a_width * np.asarray(r, dtype=float)
    b = geometry.inner_b + geometry.b_width * np.asarray(r, dtype=float)
    theta = geometry.theta_start + geometry.angle * np.asarray(s, dtype=float)
    z = geometry.z_bottom + geometry.height * np.asarray(t, dtype=float)
    x = geometry.center[0] + a * np.cos(theta)
    y = geometry.center[1] + b * np.sin(theta)
    return np.stack([x, y, z], axis=-1)


def homothetic_elliptic_sector_trig_solid_jacobian_matrix(
    r: float,
    s: float,
    t: float,
    geometry: HomotheticEllipticSectorTrigSolidGeometry,
) -> tuple[np.ndarray, float]:
    """Return analytic dx/d(r,s,t) and det(J) for the elliptic sector."""

    del t
    a = geometry.inner_a + geometry.a_width * float(r)
    b = geometry.inner_b + geometry.b_width * float(r)
    theta = geometry.theta_start + geometry.angle * float(s)
    ha = geometry.a_width
    hb = geometry.b_width
    phi = geometry.angle
    hz = geometry.height
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    J = np.array(
        [
            [ha * cos_t, -a * phi * sin_t, 0.0],
            [hb * sin_t, b * phi * cos_t, 0.0],
            [0.0, 0.0, hz],
        ],
        dtype=float,
    )
    detJ = float(hz * phi * (ha * b * cos_t * cos_t + hb * a * sin_t * sin_t))
    if detJ <= 0.0:
        raise ValueError("elliptic sector mapping has non-positive Jacobian")
    return J, detJ


def homothetic_elliptic_sector_trig_solid_B_matrix(
    r: float,
    s: float,
    t: float,
    geometry: HomotheticEllipticSectorTrigSolidGeometry,
) -> tuple[np.ndarray, float]:
    """Return 3D strain-displacement matrix B and det(J) for the elliptic solid."""

    J, detJ = homothetic_elliptic_sector_trig_solid_jacobian_matrix(r, s, t, geometry)
    dN_dnatural = annular_sector_trig_solid_shape_gradients(r, s, t, geometry.angle)
    dN_dxyz = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((6, 36), dtype=float)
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


def homothetic_elliptic_sector_trig_solid_stiffness(
    geometry: HomotheticEllipticSectorTrigSolidGeometry,
    D: np.ndarray,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return the 36x36 stiffness matrix for the elliptic trig solid element."""

    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights

    ke = np.zeros((36, 36), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            for t, wt in zip(points, weights):
                B, detJ = homothetic_elliptic_sector_trig_solid_B_matrix(
                    float(r), float(s), float(t), geometry
                )
                ke += wr * ws * wt * detJ * (B.T @ D @ B)
    return ke


def homothetic_elliptic_sector_trig_solid_strain(
    r: float,
    s: float,
    t: float,
    geometry: HomotheticEllipticSectorTrigSolidGeometry,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return [ex, ey, ez, gamma_xy, gamma_yz, gamma_zx] in the elliptic solid."""

    B, _ = homothetic_elliptic_sector_trig_solid_B_matrix(r, s, t, geometry)
    u = np.asarray(element_u, dtype=float).reshape(36)
    return B @ u


def _angle_span(theta_start: float, theta_end: float) -> float:
    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("sector angle must not exceed 2*pi")
    return angle


def _check_close(values: np.ndarray, target: float, tolerance: float, label: str) -> None:
    scale = max(1.0, abs(float(target)))
    if np.max(np.abs(np.asarray(values, dtype=float) - target)) > tolerance * scale:
        raise ValueError(f"{label} values are inconsistent")


def _wrapped_abs_difference(theta_a: float, theta_b: float) -> float:
    diff = (float(theta_b) - float(theta_a) + np.pi) % (2.0 * np.pi) - np.pi
    return abs(diff)


def _mean_angles(angles: np.ndarray) -> float:
    a = np.asarray(angles, dtype=float)
    return float(np.arctan2(np.sin(a).sum(), np.cos(a).sum()))
