from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Mesh:
    nodes: np.ndarray
    elements: np.ndarray
    element_type: str
    node_sets: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    dofs_per_node: int = 2


def disc_tri_mesh(
    radius: float = 1.0,
    radial_divisions: int = 8,
    angular_divisions: int = 48,
) -> Mesh:
    """Create a conforming triangular mesh for a disk using polar rings."""

    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if radial_divisions < 1:
        raise ValueError("radial_divisions must be at least 1")
    if angular_divisions < 3:
        raise ValueError("angular_divisions must be at least 3")

    nodes = [(0.0, 0.0)]
    rings: list[np.ndarray] = []
    theta = np.linspace(0.0, 2.0 * np.pi, angular_divisions, endpoint=False)

    for i in range(1, radial_divisions + 1):
        r = radius * i / radial_divisions
        start = len(nodes)
        for t in theta:
            nodes.append((r * np.cos(t), r * np.sin(t)))
        rings.append(np.arange(start, start + angular_divisions, dtype=int))

    elements: list[tuple[int, int, int]] = []

    first = rings[0]
    for j in range(angular_divisions):
        elements.append((0, int(first[j]), int(first[(j + 1) % angular_divisions])))

    for i in range(1, radial_divisions):
        inner = rings[i - 1]
        outer = rings[i]
        for j in range(angular_divisions):
            a = int(inner[j])
            b = int(inner[(j + 1) % angular_divisions])
            c = int(outer[j])
            d = int(outer[(j + 1) % angular_divisions])
            elements.append((a, c, d))
            elements.append((a, d, b))

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="CST",
        node_sets={
            "center": np.array([0], dtype=int),
            "outer": rings[-1].copy(),
        },
    )


def sector_mesh(
    radius: float,
    angular_divisions: int = 32,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
) -> Mesh:
    """Create a 3-node curved sector mesh that fills a circular sector to the center."""

    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    angular_node_count = angular_divisions if periodic else angular_divisions + 1
    theta_values = theta_start + angle * np.arange(angular_node_count) / angular_divisions

    cx, cy = center
    nodes = [(cx, cy)]
    outer = []
    for theta in theta_values:
        outer.append(len(nodes))
        nodes.append((cx + radius * np.cos(theta), cy + radius * np.sin(theta)))
    outer_ids = np.asarray(outer, dtype=int)

    elements: list[tuple[int, int, int]] = []
    for j in range(angular_divisions):
        j_next = (j + 1) % angular_node_count
        elements.append((0, int(outer_ids[j]), int(outer_ids[j_next])))

    node_sets = {
        "center": np.array([0], dtype=int),
        "outer": outer_ids.copy(),
    }
    if not periodic:
        node_sets["theta_start"] = np.array([0, int(outer_ids[0])], dtype=int)
        node_sets["theta_end"] = np.array([0, int(outer_ids[-1])], dtype=int)

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="SECTOR",
        node_sets=node_sets,
        metadata={
            "center": np.asarray(center, dtype=float),
            "radius": float(radius),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
        },
    )


def disk_sector_trig_mesh(
    radius: float,
    angular_divisions: int = 4,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
) -> Mesh:
    """Create a DS4 mesh for a disk or disk sector.

    Paper link: Eq. (eq:ds4_node_ordering). Each element has node order
    [center, arc-start, arc-mid, arc-end].
    """

    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    angular_subdivisions = 2 * angular_divisions
    angular_node_count = angular_subdivisions if periodic else angular_subdivisions + 1
    theta_values = theta_start + angle * np.arange(angular_node_count) / angular_subdivisions

    cx, cy = center
    nodes = [(cx, cy)]
    outer = []
    for theta in theta_values:
        outer.append(len(nodes))
        nodes.append((cx + radius * np.cos(theta), cy + radius * np.sin(theta)))
    outer_ids = np.asarray(outer, dtype=int)

    elements: list[tuple[int, int, int, int]] = []
    for j in range(angular_divisions):
        i0 = 2 * j
        i1 = (2 * j + 1) % angular_node_count
        i2 = (2 * j + 2) % angular_node_count
        elements.append((0, int(outer_ids[i0]), int(outer_ids[i1]), int(outer_ids[i2])))

    node_sets = {
        "center": np.array([0], dtype=int),
        "outer": outer_ids.copy(),
    }
    if not periodic:
        node_sets["theta_start"] = np.array([0, int(outer_ids[0])], dtype=int)
        node_sets["theta_end"] = np.array([0, int(outer_ids[-1])], dtype=int)

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="DISK_SECTOR_TRIG",
        node_sets=node_sets,
        metadata={
            "center": np.asarray(center, dtype=float),
            "radius": float(radius),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
        },
    )


def annular_sector_mesh(
    inner_radius: float,
    outer_radius: float,
    radial_divisions: int = 4,
    angular_divisions: int = 32,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
) -> Mesh:
    """Create a 4-node annular sector mesh using exact polar element geometry."""

    if inner_radius <= 0.0:
        raise ValueError("inner_radius must be positive")
    if outer_radius <= inner_radius:
        raise ValueError("outer_radius must be greater than inner_radius")
    if radial_divisions < 1:
        raise ValueError("radial_divisions must be at least 1")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    angular_node_count = angular_divisions if periodic else angular_divisions + 1

    radii = np.linspace(inner_radius, outer_radius, radial_divisions + 1)
    theta_values = theta_start + angle * np.arange(angular_node_count) / angular_divisions

    nodes = []
    rings: list[np.ndarray] = []
    cx, cy = center
    for radius in radii:
        start = len(nodes)
        for theta in theta_values:
            nodes.append((cx + radius * np.cos(theta), cy + radius * np.sin(theta)))
        rings.append(np.arange(start, start + angular_node_count, dtype=int))

    elements: list[tuple[int, int, int, int]] = []
    for i in range(radial_divisions):
        inner = rings[i]
        outer = rings[i + 1]
        for j in range(angular_divisions):
            j_next = (j + 1) % angular_node_count
            elements.append(
                (
                    int(inner[j]),
                    int(outer[j]),
                    int(outer[j_next]),
                    int(inner[j_next]),
                )
            )

    node_sets = {
        "inner": rings[0].copy(),
        "outer": rings[-1].copy(),
    }
    if not periodic:
        node_sets["theta_start"] = np.array([ring[0] for ring in rings], dtype=int)
        node_sets["theta_end"] = np.array([ring[-1] for ring in rings], dtype=int)

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="ANNULAR_SECTOR",
        node_sets=node_sets,
        metadata={
            "center": np.asarray(center, dtype=float),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
        },
    )


def annular_sector_trig_mesh(
    inner_radius: float,
    outer_radius: float,
    radial_divisions: int = 4,
    angular_divisions: int = 32,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
) -> Mesh:
    """Create an AS6 mesh for an annular sector.

    Paper link: Eq. (eq:six_node_2d_ordering). Each element has node order
    [Ri-theta1, Ro-theta1, Ri-theta2, Ro-theta2, Ri-theta3, Ro-theta3].
    """

    if inner_radius <= 0.0:
        raise ValueError("inner_radius must be positive")
    if outer_radius <= inner_radius:
        raise ValueError("outer_radius must be greater than inner_radius")
    if radial_divisions < 1:
        raise ValueError("radial_divisions must be at least 1")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    angular_node_count = 2 * angular_divisions if periodic else 2 * angular_divisions + 1

    radii = np.linspace(inner_radius, outer_radius, radial_divisions + 1)
    theta_values = theta_start + angle * np.arange(angular_node_count) / (2 * angular_divisions)

    nodes = []
    node_ids = np.empty((radial_divisions + 1, angular_node_count), dtype=int)
    cx, cy = center
    for i, radius in enumerate(radii):
        for j, theta in enumerate(theta_values):
            node_ids[i, j] = len(nodes)
            nodes.append((cx + radius * np.cos(theta), cy + radius * np.sin(theta)))

    elements: list[tuple[int, int, int, int, int, int]] = []
    for i in range(radial_divisions):
        for j in range(angular_divisions):
            j0 = 2 * j
            j1 = (j0 + 1) % angular_node_count
            j2 = (j0 + 2) % angular_node_count
            elements.append(
                (
                    int(node_ids[i, j0]),
                    int(node_ids[i + 1, j0]),
                    int(node_ids[i, j1]),
                    int(node_ids[i + 1, j1]),
                    int(node_ids[i, j2]),
                    int(node_ids[i + 1, j2]),
                )
            )

    node_sets = {
        "inner": node_ids[0, :].copy(),
        "outer": node_ids[-1, :].copy(),
    }
    if not periodic:
        node_sets["theta_start"] = np.array([row[0] for row in node_ids], dtype=int)
        node_sets["theta_end"] = np.array([row[-1] for row in node_ids], dtype=int)

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="ANNULAR_SECTOR_TRIG",
        node_sets=node_sets,
        metadata={
            "center": np.asarray(center, dtype=float),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
        },
    )


def q4_annular_sector_mesh(
    inner_radius: float,
    outer_radius: float,
    radial_divisions: int = 4,
    angular_divisions: int = 32,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
) -> Mesh:
    """Create the same polar grid as annular_sector_mesh but with straight Q4 edges."""

    mesh = annular_sector_mesh(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        radial_divisions=radial_divisions,
        angular_divisions=angular_divisions,
        theta_start=theta_start,
        theta_end=theta_end,
        center=center,
    )
    return Mesh(
        nodes=mesh.nodes,
        elements=mesh.elements,
        element_type="Q4",
        node_sets=mesh.node_sets,
        metadata=mesh.metadata,
        dofs_per_node=2,
    )


def cylindrical_sector_solid_mesh(
    radius: float,
    height: float,
    angular_divisions: int = 16,
    axial_divisions: int = 1,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
    z_bottom: float = 0.0,
) -> Mesh:
    """Create a 6-node cylindrical sector solid mesh including the center axis."""

    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if height <= 0.0:
        raise ValueError("height must be positive")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")
    if axial_divisions < 1:
        raise ValueError("axial_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    angular_node_count = angular_divisions if periodic else angular_divisions + 1
    theta_values = theta_start + angle * np.arange(angular_node_count) / angular_divisions
    z_values = np.linspace(z_bottom, z_bottom + height, axial_divisions + 1)

    cx, cy = center
    nodes: list[tuple[float, float, float]] = []
    axis_ids = np.empty(axial_divisions + 1, dtype=int)
    outer_ids = np.empty((axial_divisions + 1, angular_node_count), dtype=int)
    for k, z in enumerate(z_values):
        axis_ids[k] = len(nodes)
        nodes.append((cx, cy, float(z)))
        for j, theta in enumerate(theta_values):
            outer_ids[k, j] = len(nodes)
            nodes.append((cx + radius * np.cos(theta), cy + radius * np.sin(theta), float(z)))

    elements: list[tuple[int, int, int, int, int, int]] = []
    for k in range(axial_divisions):
        for j in range(angular_divisions):
            j_next = (j + 1) % angular_node_count
            elements.append(
                (
                    int(axis_ids[k]),
                    int(outer_ids[k, j]),
                    int(outer_ids[k, j_next]),
                    int(axis_ids[k + 1]),
                    int(outer_ids[k + 1, j]),
                    int(outer_ids[k + 1, j_next]),
                )
            )

    node_sets = {
        "axis": axis_ids.copy(),
        "outer": np.unique(outer_ids.reshape(-1)),
        "z_bottom": np.concatenate(([axis_ids[0]], outer_ids[0, :])).astype(int),
        "z_top": np.concatenate(([axis_ids[-1]], outer_ids[-1, :])).astype(int),
    }
    if not periodic:
        node_sets["theta_start"] = np.unique(
            np.concatenate((axis_ids, outer_ids[:, 0]))
        ).astype(int)
        node_sets["theta_end"] = np.unique(
            np.concatenate((axis_ids, outer_ids[:, -1]))
        ).astype(int)

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="SECTOR_SOLID",
        node_sets=node_sets,
        metadata={
            "center": np.asarray(center, dtype=float),
            "radius": float(radius),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
            "z_bottom": float(z_bottom),
            "z_top": float(z_bottom + height),
        },
        dofs_per_node=3,
    )


def annular_sector_solid_mesh(
    inner_radius: float,
    outer_radius: float,
    height: float,
    radial_divisions: int = 2,
    angular_divisions: int = 16,
    axial_divisions: int = 1,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
    z_bottom: float = 0.0,
) -> Mesh:
    """Create an 8-node cylindrical annular sector solid mesh."""

    if inner_radius <= 0.0:
        raise ValueError("inner_radius must be positive")
    if outer_radius <= inner_radius:
        raise ValueError("outer_radius must be greater than inner_radius")
    if height <= 0.0:
        raise ValueError("height must be positive")
    if radial_divisions < 1:
        raise ValueError("radial_divisions must be at least 1")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")
    if axial_divisions < 1:
        raise ValueError("axial_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    angular_node_count = angular_divisions if periodic else angular_divisions + 1

    radii = np.linspace(inner_radius, outer_radius, radial_divisions + 1)
    theta_values = theta_start + angle * np.arange(angular_node_count) / angular_divisions
    z_values = np.linspace(z_bottom, z_bottom + height, axial_divisions + 1)

    nodes = []
    node_ids = np.empty(
        (axial_divisions + 1, radial_divisions + 1, angular_node_count),
        dtype=int,
    )
    cx, cy = center
    for k, z in enumerate(z_values):
        for i, radius in enumerate(radii):
            for j, theta in enumerate(theta_values):
                node_ids[k, i, j] = len(nodes)
                nodes.append((cx + radius * np.cos(theta), cy + radius * np.sin(theta), z))

    elements: list[tuple[int, int, int, int, int, int, int, int]] = []
    for k in range(axial_divisions):
        for i in range(radial_divisions):
            for j in range(angular_divisions):
                j_next = (j + 1) % angular_node_count
                elements.append(
                    (
                        int(node_ids[k, i, j]),
                        int(node_ids[k, i + 1, j]),
                        int(node_ids[k, i + 1, j_next]),
                        int(node_ids[k, i, j_next]),
                        int(node_ids[k + 1, i, j]),
                        int(node_ids[k + 1, i + 1, j]),
                        int(node_ids[k + 1, i + 1, j_next]),
                        int(node_ids[k + 1, i, j_next]),
                    )
                )

    node_sets = {
        "inner": np.unique(node_ids[:, 0, :].reshape(-1)),
        "outer": np.unique(node_ids[:, -1, :].reshape(-1)),
        "z_bottom": np.unique(node_ids[0, :, :].reshape(-1)),
        "z_top": np.unique(node_ids[-1, :, :].reshape(-1)),
    }
    if not periodic:
        node_sets["theta_start"] = np.unique(node_ids[:, :, 0].reshape(-1))
        node_sets["theta_end"] = np.unique(node_ids[:, :, -1].reshape(-1))

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="ANNULAR_SECTOR_SOLID",
        node_sets=node_sets,
        metadata={
            "center": np.asarray(center, dtype=float),
            "inner_radius": float(inner_radius),
            "outer_radius": float(outer_radius),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
            "z_bottom": float(z_bottom),
            "z_top": float(z_bottom + height),
        },
        dofs_per_node=3,
    )


def annular_sector_trig_solid_mesh(
    inner_radius: float,
    outer_radius: float,
    height: float,
    radial_divisions: int = 2,
    angular_divisions: int = 16,
    axial_divisions: int = 1,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
    z_bottom: float = 0.0,
) -> Mesh:
    """Create a 12-node trigonometric cylindrical annular sector solid mesh."""

    if inner_radius <= 0.0:
        raise ValueError("inner_radius must be positive")
    if outer_radius <= inner_radius:
        raise ValueError("outer_radius must be greater than inner_radius")
    if height <= 0.0:
        raise ValueError("height must be positive")
    if radial_divisions < 1:
        raise ValueError("radial_divisions must be at least 1")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")
    if axial_divisions < 1:
        raise ValueError("axial_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    angular_node_count = 2 * angular_divisions if periodic else 2 * angular_divisions + 1

    radii = np.linspace(inner_radius, outer_radius, radial_divisions + 1)
    theta_values = theta_start + angle * np.arange(angular_node_count) / (2 * angular_divisions)
    z_values = np.linspace(z_bottom, z_bottom + height, axial_divisions + 1)

    nodes = []
    node_ids = np.empty(
        (axial_divisions + 1, radial_divisions + 1, angular_node_count),
        dtype=int,
    )
    cx, cy = center
    for k, z in enumerate(z_values):
        for i, radius in enumerate(radii):
            for j, theta in enumerate(theta_values):
                node_ids[k, i, j] = len(nodes)
                nodes.append((cx + radius * np.cos(theta), cy + radius * np.sin(theta), z))

    elements: list[tuple[int, ...]] = []
    for k in range(axial_divisions):
        for i in range(radial_divisions):
            for j in range(angular_divisions):
                j0 = 2 * j
                j1 = (j0 + 1) % angular_node_count
                j2 = (j0 + 2) % angular_node_count
                elements.append(
                    (
                        int(node_ids[k, i, j0]),
                        int(node_ids[k, i + 1, j0]),
                        int(node_ids[k, i, j1]),
                        int(node_ids[k, i + 1, j1]),
                        int(node_ids[k, i, j2]),
                        int(node_ids[k, i + 1, j2]),
                        int(node_ids[k + 1, i, j0]),
                        int(node_ids[k + 1, i + 1, j0]),
                        int(node_ids[k + 1, i, j1]),
                        int(node_ids[k + 1, i + 1, j1]),
                        int(node_ids[k + 1, i, j2]),
                        int(node_ids[k + 1, i + 1, j2]),
                    )
                )

    node_sets = {
        "inner": np.unique(node_ids[:, 0, :].reshape(-1)),
        "outer": np.unique(node_ids[:, -1, :].reshape(-1)),
        "z_bottom": np.unique(node_ids[0, :, :].reshape(-1)),
        "z_top": np.unique(node_ids[-1, :, :].reshape(-1)),
    }
    if not periodic:
        node_sets["theta_start"] = np.unique(node_ids[:, :, 0].reshape(-1))
        node_sets["theta_end"] = np.unique(node_ids[:, :, -1].reshape(-1))

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="ANNULAR_SECTOR_TRIG_SOLID",
        node_sets=node_sets,
        metadata={
            "center": np.asarray(center, dtype=float),
            "inner_radius": float(inner_radius),
            "outer_radius": float(outer_radius),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
            "z_bottom": float(z_bottom),
            "z_top": float(z_bottom + height),
        },
        dofs_per_node=3,
    )


def annular_sector_trig18_solid_mesh(
    inner_radius: float,
    outer_radius: float,
    height: float,
    radial_divisions: int = 2,
    angular_divisions: int = 16,
    axial_divisions: int = 1,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
    z_bottom: float = 0.0,
) -> Mesh:
    """Create an 18-node radial-quadratic trigonometric annular sector solid mesh."""

    if inner_radius <= 0.0:
        raise ValueError("inner_radius must be positive")
    if outer_radius <= inner_radius:
        raise ValueError("outer_radius must be greater than inner_radius")
    if height <= 0.0:
        raise ValueError("height must be positive")
    if radial_divisions < 1:
        raise ValueError("radial_divisions must be at least 1")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")
    if axial_divisions < 1:
        raise ValueError("axial_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    radial_node_count = 2 * radial_divisions + 1
    angular_node_count = 2 * angular_divisions if periodic else 2 * angular_divisions + 1

    radii = inner_radius + (outer_radius - inner_radius) * np.arange(radial_node_count) / (
        2 * radial_divisions
    )
    theta_values = theta_start + angle * np.arange(angular_node_count) / (2 * angular_divisions)
    z_values = np.linspace(z_bottom, z_bottom + height, axial_divisions + 1)

    nodes = []
    node_ids = np.empty(
        (axial_divisions + 1, radial_node_count, angular_node_count),
        dtype=int,
    )
    cx, cy = center
    for k, z in enumerate(z_values):
        for i, radius in enumerate(radii):
            for j, theta in enumerate(theta_values):
                node_ids[k, i, j] = len(nodes)
                nodes.append((cx + radius * np.cos(theta), cy + radius * np.sin(theta), z))

    elements: list[tuple[int, ...]] = []
    for k in range(axial_divisions):
        for i in range(radial_divisions):
            i0 = 2 * i
            i1 = i0 + 1
            i2 = i0 + 2
            for j in range(angular_divisions):
                j0 = 2 * j
                j1 = (j0 + 1) % angular_node_count
                j2 = (j0 + 2) % angular_node_count
                bottom = [
                    int(node_ids[k, i0, j0]),
                    int(node_ids[k, i1, j0]),
                    int(node_ids[k, i2, j0]),
                    int(node_ids[k, i0, j1]),
                    int(node_ids[k, i1, j1]),
                    int(node_ids[k, i2, j1]),
                    int(node_ids[k, i0, j2]),
                    int(node_ids[k, i1, j2]),
                    int(node_ids[k, i2, j2]),
                ]
                top = [
                    int(node_ids[k + 1, i0, j0]),
                    int(node_ids[k + 1, i1, j0]),
                    int(node_ids[k + 1, i2, j0]),
                    int(node_ids[k + 1, i0, j1]),
                    int(node_ids[k + 1, i1, j1]),
                    int(node_ids[k + 1, i2, j1]),
                    int(node_ids[k + 1, i0, j2]),
                    int(node_ids[k + 1, i1, j2]),
                    int(node_ids[k + 1, i2, j2]),
                ]
                elements.append(tuple(bottom + top))

    node_sets = {
        "inner": np.unique(node_ids[:, 0, :].reshape(-1)),
        "outer": np.unique(node_ids[:, -1, :].reshape(-1)),
        "z_bottom": np.unique(node_ids[0, :, :].reshape(-1)),
        "z_top": np.unique(node_ids[-1, :, :].reshape(-1)),
    }
    if not periodic:
        node_sets["theta_start"] = np.unique(node_ids[:, :, 0].reshape(-1))
        node_sets["theta_end"] = np.unique(node_ids[:, :, -1].reshape(-1))

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="ANNULAR_SECTOR_TRIG18_SOLID",
        node_sets=node_sets,
        metadata={
            "center": np.asarray(center, dtype=float),
            "inner_radius": float(inner_radius),
            "outer_radius": float(outer_radius),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
            "z_bottom": float(z_bottom),
            "z_top": float(z_bottom + height),
        },
        dofs_per_node=3,
    )


def homothetic_elliptic_sector_trig_solid_mesh(
    inner_a: float,
    inner_b: float,
    outer_a: float,
    outer_b: float,
    height: float,
    radial_divisions: int = 2,
    angular_divisions: int = 16,
    axial_divisions: int = 1,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
    z_bottom: float = 0.0,
) -> Mesh:
    """Create a 12-node trigonometric homothetic elliptic annular sector mesh."""

    if inner_a <= 0.0 or inner_b <= 0.0:
        raise ValueError("inner semi-axes must be positive")
    if outer_a <= inner_a:
        raise ValueError("outer_a must be greater than inner_a")
    if outer_b <= inner_b:
        raise ValueError("outer_b must be greater than inner_b")
    if not np.isclose(inner_b / inner_a, outer_b / outer_a):
        raise ValueError("homothetic elliptic sectors require inner_b/inner_a = outer_b/outer_a")
    if height <= 0.0:
        raise ValueError("height must be positive")
    if radial_divisions < 1:
        raise ValueError("radial_divisions must be at least 1")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")
    if axial_divisions < 1:
        raise ValueError("axial_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    angular_node_count = 2 * angular_divisions if periodic else 2 * angular_divisions + 1

    a_values = np.linspace(inner_a, outer_a, radial_divisions + 1)
    b_values = np.linspace(inner_b, outer_b, radial_divisions + 1)
    theta_values = theta_start + angle * np.arange(angular_node_count) / (2 * angular_divisions)
    z_values = np.linspace(z_bottom, z_bottom + height, axial_divisions + 1)

    nodes = []
    node_ids = np.empty(
        (axial_divisions + 1, radial_divisions + 1, angular_node_count),
        dtype=int,
    )
    cx, cy = center
    for k, z in enumerate(z_values):
        for i, (a, b) in enumerate(zip(a_values, b_values)):
            for j, theta in enumerate(theta_values):
                node_ids[k, i, j] = len(nodes)
                nodes.append((cx + a * np.cos(theta), cy + b * np.sin(theta), z))

    elements: list[tuple[int, ...]] = []
    element_geometries: list[tuple[float, ...]] = []
    for k in range(axial_divisions):
        for i in range(radial_divisions):
            for j in range(angular_divisions):
                j0 = 2 * j
                j1 = (j0 + 1) % angular_node_count
                j2 = (j0 + 2) % angular_node_count
                elements.append(
                    (
                        int(node_ids[k, i, j0]),
                        int(node_ids[k, i + 1, j0]),
                        int(node_ids[k, i, j1]),
                        int(node_ids[k, i + 1, j1]),
                        int(node_ids[k, i, j2]),
                        int(node_ids[k, i + 1, j2]),
                        int(node_ids[k + 1, i, j0]),
                        int(node_ids[k + 1, i + 1, j0]),
                        int(node_ids[k + 1, i, j1]),
                        int(node_ids[k + 1, i + 1, j1]),
                        int(node_ids[k + 1, i, j2]),
                        int(node_ids[k + 1, i + 1, j2]),
                    )
                )
                local_theta_start = theta_start + angle * j / angular_divisions
                local_theta_end = theta_start + angle * (j + 1) / angular_divisions
                element_geometries.append(
                    (
                        float(a_values[i]),
                        float(b_values[i]),
                        float(a_values[i + 1]),
                        float(b_values[i + 1]),
                        float(local_theta_start),
                        float(local_theta_end),
                        float(z_values[k]),
                        float(z_values[k + 1]),
                    )
                )

    node_sets = {
        "inner": np.unique(node_ids[:, 0, :].reshape(-1)),
        "outer": np.unique(node_ids[:, -1, :].reshape(-1)),
        "z_bottom": np.unique(node_ids[0, :, :].reshape(-1)),
        "z_top": np.unique(node_ids[-1, :, :].reshape(-1)),
    }
    if not periodic:
        node_sets["theta_start"] = np.unique(node_ids[:, :, 0].reshape(-1))
        node_sets["theta_end"] = np.unique(node_ids[:, :, -1].reshape(-1))

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="HOMOTHETIC_ELLIPTIC_SECTOR_TRIG_SOLID",
        node_sets=node_sets,
        metadata={
            "center": np.asarray(center, dtype=float),
            "inner_a": float(inner_a),
            "inner_b": float(inner_b),
            "outer_a": float(outer_a),
            "outer_b": float(outer_b),
            "axis_ratio": float(inner_b / inner_a),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
            "z_bottom": float(z_bottom),
            "z_top": float(z_bottom + height),
            "element_geometries": element_geometries,
        },
        dofs_per_node=3,
    )


def h8_annular_sector_solid_mesh(
    inner_radius: float,
    outer_radius: float,
    height: float,
    radial_divisions: int = 2,
    angular_divisions: int = 16,
    axial_divisions: int = 1,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
    z_bottom: float = 0.0,
) -> Mesh:
    """Create the same cylindrical grid as solid sector mesh but with standard H8 cells."""

    mesh = annular_sector_solid_mesh(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        height=height,
        radial_divisions=radial_divisions,
        angular_divisions=angular_divisions,
        axial_divisions=axial_divisions,
        theta_start=theta_start,
        theta_end=theta_end,
        center=center,
        z_bottom=z_bottom,
    )
    return Mesh(
        nodes=mesh.nodes,
        elements=mesh.elements,
        element_type="H8",
        node_sets=mesh.node_sets,
        metadata=mesh.metadata,
        dofs_per_node=3,
    )


def h20_annular_sector_solid_mesh(
    inner_radius: float,
    outer_radius: float,
    height: float,
    radial_divisions: int = 2,
    angular_divisions: int = 8,
    axial_divisions: int = 1,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
    z_bottom: float = 0.0,
) -> Mesh:
    """Create a 20-node quadratic hexahedral mesh on a cylindrical grid."""

    if inner_radius <= 0.0:
        raise ValueError("inner_radius must be positive")
    if outer_radius <= inner_radius:
        raise ValueError("outer_radius must be greater than inner_radius")
    if height <= 0.0:
        raise ValueError("height must be positive")
    if radial_divisions < 1:
        raise ValueError("radial_divisions must be at least 1")
    if angular_divisions < 1:
        raise ValueError("angular_divisions must be at least 1")
    if axial_divisions < 1:
        raise ValueError("axial_divisions must be at least 1")

    angle = float(theta_end) - float(theta_start)
    if angle <= 0.0:
        raise ValueError("theta_end must be greater than theta_start")
    if angle > 2.0 * np.pi:
        raise ValueError("angle span must not exceed 2*pi")

    periodic = np.isclose(angle, 2.0 * np.pi)
    angular_node_count = 2 * angular_divisions if periodic else 2 * angular_divisions + 1
    radial_node_count = 2 * radial_divisions + 1
    axial_node_count = 2 * axial_divisions + 1

    nodes: list[tuple[float, float, float]] = []
    node_map: dict[tuple[int, int, int], int] = {}
    cx, cy = center

    def node_id(k: int, i: int, j: int) -> int:
        jj = j % angular_node_count if periodic else j
        key = (k, i, jj)
        if key not in node_map:
            radius = inner_radius + (outer_radius - inner_radius) * i / (2 * radial_divisions)
            theta = theta_start + angle * jj / (2 * angular_divisions)
            z = z_bottom + height * k / (2 * axial_divisions)
            node_map[key] = len(nodes)
            nodes.append((cx + radius * np.cos(theta), cy + radius * np.sin(theta), z))
        return node_map[key]

    elements: list[tuple[int, ...]] = []
    for k in range(axial_divisions):
        K = 2 * k
        for i in range(radial_divisions):
            I = 2 * i
            for j in range(angular_divisions):
                J = 2 * j
                elements.append(
                    (
                        node_id(K, I, J),
                        node_id(K, I + 2, J),
                        node_id(K, I + 2, J + 2),
                        node_id(K, I, J + 2),
                        node_id(K + 2, I, J),
                        node_id(K + 2, I + 2, J),
                        node_id(K + 2, I + 2, J + 2),
                        node_id(K + 2, I, J + 2),
                        node_id(K, I + 1, J),
                        node_id(K, I + 2, J + 1),
                        node_id(K, I + 1, J + 2),
                        node_id(K, I, J + 1),
                        node_id(K + 2, I + 1, J),
                        node_id(K + 2, I + 2, J + 1),
                        node_id(K + 2, I + 1, J + 2),
                        node_id(K + 2, I, J + 1),
                        node_id(K + 1, I, J),
                        node_id(K + 1, I + 2, J),
                        node_id(K + 1, I + 2, J + 2),
                        node_id(K + 1, I, J + 2),
                    )
                )

    node_sets: dict[str, list[int]] = {
        "inner": [],
        "outer": [],
        "z_bottom": [],
        "z_top": [],
    }
    if not periodic:
        node_sets["theta_start"] = []
        node_sets["theta_end"] = []

    for (k, i, j), idx in node_map.items():
        if i == 0:
            node_sets["inner"].append(idx)
        if i == radial_node_count - 1:
            node_sets["outer"].append(idx)
        if k == 0:
            node_sets["z_bottom"].append(idx)
        if k == axial_node_count - 1:
            node_sets["z_top"].append(idx)
        if not periodic:
            if j == 0:
                node_sets["theta_start"].append(idx)
            if j == angular_node_count - 1:
                node_sets["theta_end"].append(idx)

    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="H20",
        node_sets={name: np.array(sorted(values), dtype=int) for name, values in node_sets.items()},
        metadata={
            "center": np.asarray(center, dtype=float),
            "inner_radius": float(inner_radius),
            "outer_radius": float(outer_radius),
            "theta_start": float(theta_start),
            "theta_end": float(theta_end),
            "periodic_angle": bool(periodic),
            "z_bottom": float(z_bottom),
            "z_top": float(z_bottom + height),
        },
        dofs_per_node=3,
    )
