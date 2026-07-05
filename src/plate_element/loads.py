from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

from .hexahedron import h20_shape_derivatives, h20_shape_functions
from .mesh import Mesh
from .sector import (
    AnnularSectorGeometry,
    AnnularSectorTrigGeometry,
    annular_sector_shape_functions,
    annular_sector_trig_shape_functions,
)
from .solid import (
    AnnularSectorSolidGeometry,
    AnnularSectorTrig18SolidGeometry,
    AnnularSectorTrigSolidGeometry,
    HomotheticEllipticSectorTrigSolidGeometry,
    annular_sector_solid_shape_functions,
    annular_sector_trig18_solid_shape_functions,
    annular_sector_trig_solid_shape_functions,
)


def inner_circular_pressure_load_2d(
    mesh: Mesh,
    pressure: float,
    thickness: float = 1.0,
    quadrature_order: int = 5,
) -> np.ndarray:
    """Return global nodal load vector for pressure on a 2D inner circular edge.

    This is the plane-stress counterpart of the pressure loading used in the
    paper's Lame annulus benchmark. AS6 and curved4 integrate over the exact
    circular edge. A straight-sided Q4 mesh integrates over its chordal edge,
    matching the comparison described in Section (sec:lame_2d_cylinder_benchmark).
    """

    if mesh.dofs_per_node != 2:
        raise ValueError("2D circular pressure requires a 2D mesh")
    if pressure < 0.0:
        raise ValueError("pressure must be non-negative")
    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float).reshape(2)
    inner_radius = float(np.min(np.linalg.norm(mesh.nodes - center, axis=1)))
    points, weights = _unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        radii = np.linalg.norm(coords - center, axis=1)
        element_type = mesh.element_type.upper()

        if element_type == "ANNULAR_SECTOR_TRIG":
            geometry = AnnularSectorTrigGeometry.from_nodes(center, coords)
            if not np.isclose(geometry.inner_radius, inner_radius):
                continue
            local = np.zeros((6, 2), dtype=float)
            line_jacobian = geometry.inner_radius * geometry.angle
            for s, ws in zip(points, weights):
                theta = geometry.theta_start + geometry.angle * float(s)
                radial = np.array([np.cos(theta), np.sin(theta)], dtype=float)
                N = annular_sector_trig_shape_functions(0.0, float(s), geometry.angle)
                local += pressure * thickness * ws * line_jacobian * N[:, None] * radial
            _scatter_vector_load_2d(loads, conn, local)

        elif element_type == "ANNULAR_SECTOR":
            geometry = AnnularSectorGeometry.from_nodes(center, *coords)
            if not np.isclose(geometry.inner_radius, inner_radius):
                continue
            local = np.zeros((4, 2), dtype=float)
            line_jacobian = geometry.inner_radius * geometry.angle
            for s, ws in zip(points, weights):
                theta = geometry.theta_start + geometry.angle * float(s)
                radial = np.array([np.cos(theta), np.sin(theta)], dtype=float)
                N = annular_sector_shape_functions(0.0, float(s))
                local += pressure * thickness * ws * line_jacobian * N[:, None] * radial
            _scatter_vector_load_2d(loads, conn, local)

        elif element_type == "Q4":
            # Chordal comparison: Q4 has no exact circular edge, so the
            # pressure resultant is distributed over the straight inner side.
            if not np.allclose(radii[[0, 3]], inner_radius):
                continue
            p0 = coords[0]
            p3 = coords[3]
            tangent = p3 - p0
            length = float(np.linalg.norm(tangent))
            if length <= 0.0:
                continue
            normal = np.array([tangent[1], -tangent[0]], dtype=float) / length
            midpoint = 0.5 * (p0 + p3) - center
            if np.dot(normal, midpoint) < 0.0:
                normal *= -1.0
            local = np.zeros((4, 2), dtype=float)
            local[0] += 0.5 * pressure * thickness * length * normal
            local[3] += 0.5 * pressure * thickness * length * normal
            _scatter_vector_load_2d(loads, conn, local)

        else:
            raise ValueError(f"Unsupported 2D pressure mesh type: {mesh.element_type}")

    return loads


def inner_cylindrical_pressure_load(
    mesh: Mesh,
    pressure: float,
    quadrature_order: int = 2,
) -> np.ndarray:
    """Return global nodal load vector for pressure on the inner cylindrical face."""

    if mesh.dofs_per_node != 3:
        raise ValueError("inner cylindrical pressure requires a 3D mesh")
    if pressure < 0.0:
        raise ValueError("pressure must be non-negative")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")

    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    element_type = mesh.element_type.upper()
    if element_type == "ANNULAR_SECTOR_SOLID":
        _add_curved_inner_pressure(loads, mesh, pressure, quadrature_order)
    elif element_type == "ANNULAR_SECTOR_TRIG_SOLID":
        _add_trig_inner_pressure(loads, mesh, pressure, max(4, quadrature_order))
    elif element_type == "ANNULAR_SECTOR_TRIG18_SOLID":
        _add_trig18_inner_pressure(loads, mesh, pressure, max(4, quadrature_order))
    elif element_type == "H8":
        _add_h8_inner_pressure(loads, mesh, pressure, quadrature_order)
    elif element_type == "H20":
        _add_h20_inner_pressure(loads, mesh, pressure, max(3, quadrature_order))
    else:
        raise ValueError(f"Unsupported mesh type for cylindrical pressure: {mesh.element_type}")
    return loads


def inner_elliptic_pressure_load(
    mesh: Mesh,
    pressure: float,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return global nodal load vector for pressure on an inner elliptic surface."""

    if mesh.dofs_per_node != 3:
        raise ValueError("inner elliptic pressure requires a 3D mesh")
    if pressure < 0.0:
        raise ValueError("pressure must be non-negative")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")
    if mesh.element_type.upper() != "HOMOTHETIC_ELLIPTIC_SECTOR_TRIG_SOLID":
        raise ValueError("inner elliptic pressure requires an elliptic trig sector mesh")

    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    points, weights = _unit_gauss(quadrature_order)
    global_inner_a = float(mesh.metadata["inner_a"])

    for element_index, conn in enumerate(mesh.elements):
        geometry = _elliptic_geometry_from_mesh(mesh, element_index)
        if not np.isclose(geometry.inner_a, global_inner_a):
            continue

        local = np.zeros((12, 3), dtype=float)
        for s, ws in zip(points, weights):
            theta = geometry.theta_start + geometry.angle * s
            area_vector = np.array(
                [
                    geometry.inner_b * geometry.angle * geometry.height * np.cos(theta),
                    geometry.inner_a * geometry.angle * geometry.height * np.sin(theta),
                    0.0,
                ],
                dtype=float,
            )
            for t, wt in zip(points, weights):
                N = annular_sector_trig_solid_shape_functions(0.0, s, t, geometry.angle)
                local += pressure * ws * wt * N[:, None] * area_vector

        _scatter_vector_load(loads, conn, local)

    return loads


def _add_curved_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure: float,
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = _unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorSolidGeometry.from_nodes(center, coords)
        if not np.isclose(geometry.inner_radius, global_inner):
            continue

        local = np.zeros((8, 3), dtype=float)
        dA = geometry.inner_radius * geometry.angle * geometry.height
        for eta, wt in zip(points, weights):
            theta = geometry.theta_start + geometry.angle * eta
            radial = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
            for zeta, wz in zip(points, weights):
                N = annular_sector_solid_shape_functions(0.0, eta, zeta)
                local += (pressure * wt * wz * dA) * N[:, None] * radial

        _scatter_vector_load(loads, conn, local)


def _add_trig_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure: float,
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = _unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
        if not np.isclose(geometry.inner_radius, global_inner):
            continue

        local = np.zeros((12, 3), dtype=float)
        dA = geometry.inner_radius * geometry.angle * geometry.height
        for s, ws in zip(points, weights):
            theta = geometry.theta_start + geometry.angle * s
            radial = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
            for t, wt in zip(points, weights):
                N = annular_sector_trig_solid_shape_functions(0.0, s, t, geometry.angle)
                local += (pressure * ws * wt * dA) * N[:, None] * radial

        _scatter_vector_load(loads, conn, local)


def _add_trig18_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure: float,
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = _unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrig18SolidGeometry.from_nodes(center, coords)
        if not np.isclose(geometry.inner_radius, global_inner):
            continue

        local = np.zeros((18, 3), dtype=float)
        dA = geometry.inner_radius * geometry.angle * geometry.height
        for s, ws in zip(points, weights):
            theta = geometry.theta_start + geometry.angle * s
            radial = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
            for t, wt in zip(points, weights):
                N = annular_sector_trig18_solid_shape_functions(0.0, s, t, geometry.angle)
                local += (pressure * ws * wt * dA) * N[:, None] * radial

        _scatter_vector_load(loads, conn, local)


def _add_h8_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure: float,
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = leggauss(quadrature_order)
    face_ids = np.array([0, 3, 7, 4], dtype=int)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        face_coords = coords[face_ids]
        radii = np.linalg.norm(face_coords[:, :2] - center, axis=1)
        if not np.allclose(radii, global_inner):
            continue

        local = np.zeros((8, 3), dtype=float)
        centroid_radial = np.mean(face_coords[:, :2] - center, axis=0)
        for s, ws in zip(points, weights):
            for t, wt in zip(points, weights):
                N, dN_ds, dN_dt = _q4_face_shape(float(s), float(t))
                tangent_s = dN_ds @ face_coords
                tangent_t = dN_dt @ face_coords
                area_vector = np.cross(tangent_s, tangent_t)
                if np.dot(area_vector[:2], centroid_radial) < 0.0:
                    area_vector *= -1.0
                local[face_ids] += pressure * ws * wt * N[:, None] * area_vector

        _scatter_vector_load(loads, conn, local)


def _add_h20_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure: float,
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = leggauss(quadrature_order)
    face_ids = np.array([0, 3, 7, 4, 11, 15, 19, 16], dtype=int)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        face_coords = coords[face_ids]
        radii = np.linalg.norm(face_coords[:, :2] - center, axis=1)
        if not np.allclose(radii, global_inner):
            continue

        local = np.zeros((20, 3), dtype=float)
        centroid_radial = np.mean(face_coords[:, :2] - center, axis=0)
        for eta, wt in zip(points, weights):
            for zeta, wz in zip(points, weights):
                N = h20_shape_functions(-1.0, float(eta), float(zeta))
                dN = h20_shape_derivatives(-1.0, float(eta), float(zeta))
                tangent_eta = dN[1] @ coords
                tangent_zeta = dN[2] @ coords
                area_vector = np.cross(tangent_eta, tangent_zeta)
                if np.dot(area_vector[:2], centroid_radial) < 0.0:
                    area_vector *= -1.0
                local += pressure * wt * wz * N[:, None] * area_vector

        _scatter_vector_load(loads, conn, local)


def _scatter_vector_load(loads: np.ndarray, conn: np.ndarray, local: np.ndarray) -> None:
    for local_id, node_id in enumerate(conn):
        i = int(node_id)
        loads[3 * i : 3 * i + 3] += local[local_id]


def _scatter_vector_load_2d(loads: np.ndarray, conn: np.ndarray, local: np.ndarray) -> None:
    for local_id, node_id in enumerate(conn):
        i = int(node_id)
        loads[2 * i : 2 * i + 2] += local[local_id]


def _elliptic_geometry_from_mesh(
    mesh: Mesh,
    element_index: int,
) -> HomotheticEllipticSectorTrigSolidGeometry:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    params = mesh.metadata["element_geometries"][element_index]
    ai, bi, ao, bo, theta_start, theta_end, z_bottom, z_top = params
    return HomotheticEllipticSectorTrigSolidGeometry(
        center=(float(center[0]), float(center[1])),
        inner_a=float(ai),
        inner_b=float(bi),
        outer_a=float(ao),
        outer_b=float(bo),
        theta_start=float(theta_start),
        theta_end=float(theta_end),
        z_bottom=float(z_bottom),
        z_top=float(z_top),
    )


def _q4_face_shape(s: float, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = 0.25 * np.array(
        [
            (1.0 - s) * (1.0 - t),
            (1.0 + s) * (1.0 - t),
            (1.0 + s) * (1.0 + t),
            (1.0 - s) * (1.0 + t),
        ],
        dtype=float,
    )
    dN_ds = 0.25 * np.array(
        [
            -(1.0 - t),
            1.0 - t,
            1.0 + t,
            -(1.0 + t),
        ],
        dtype=float,
    )
    dN_dt = 0.25 * np.array(
        [
            -(1.0 - s),
            -(1.0 + s),
            1.0 + s,
            1.0 - s,
        ],
        dtype=float,
    )
    return N, dN_ds, dN_dt


def _unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights
