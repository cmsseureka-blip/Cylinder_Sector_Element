from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.linalg import spsolve

from .elements import cst_stiffness, q4_stiffness
from .hexahedron import h8_stiffness, h20_stiffness
from .mesh import Mesh
from .sector import (
    AnnularSectorGeometry,
    AnnularSectorTrigGeometry,
    DiskSectorTrigGeometry,
    SectorGeometry,
    annular_sector_stiffness,
    annular_sector_trig_stiffness,
    disk_sector_trig_stiffness,
    sector_stiffness,
)
from .solid import (
    AnnularSectorSolidGeometry,
    AnnularSectorTrig18SolidGeometry,
    AnnularSectorTrigSolidGeometry,
    HomotheticEllipticSectorTrigSolidGeometry,
    SectorSolidGeometry,
    annular_sector_solid_stiffness,
    annular_sector_trig18_solid_stiffness,
    annular_sector_trig_solid_stiffness,
    homothetic_elliptic_sector_trig_solid_stiffness,
    sector_solid_stiffness,
)


@dataclass(frozen=True)
class FEMResult:
    displacement: np.ndarray
    reactions: np.ndarray
    fixed_dofs: np.ndarray
    free_dofs: np.ndarray


def node_dofs(node_id: int, dofs_per_node: int = 2) -> tuple[int, ...]:
    base = dofs_per_node * int(node_id)
    return tuple(range(base, base + dofs_per_node))


def element_dofs(connectivity: np.ndarray, dofs_per_node: int = 2) -> np.ndarray:
    conn = np.asarray(connectivity, dtype=int)
    dofs = np.empty(dofs_per_node * len(conn), dtype=int)
    for offset in range(dofs_per_node):
        dofs[offset::dofs_per_node] = dofs_per_node * conn + offset
    return dofs


def assemble_stiffness(
    mesh: Mesh,
    D: np.ndarray,
    thickness: float = 1.0,
) -> csr_matrix:
    """Assemble global stiffness for supported plane stress elements."""

    dofs_per_node = int(mesh.dofs_per_node)
    ndof = dofs_per_node * len(mesh.nodes)
    K = lil_matrix((ndof, ndof), dtype=float)

    for element_index, conn in enumerate(mesh.elements):
        coords = mesh.nodes[conn]
        element_type = mesh.element_type.upper()
        if element_type == "ANNULAR_SECTOR_SOLID":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorSolidGeometry.from_nodes(center, coords)
            ke = annular_sector_solid_stiffness(geometry, D)
        elif element_type == "ANNULAR_SECTOR_TRIG_SOLID":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
            ke = annular_sector_trig_solid_stiffness(geometry, coords, D)
        elif element_type == "ANNULAR_SECTOR_TRIG18_SOLID":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorTrig18SolidGeometry.from_nodes(center, coords)
            ke = annular_sector_trig18_solid_stiffness(geometry, coords, D)
        elif element_type == "HOMOTHETIC_ELLIPTIC_SECTOR_TRIG_SOLID":
            geometry = _elliptic_geometry_from_mesh(mesh, element_index)
            ke = homothetic_elliptic_sector_trig_solid_stiffness(geometry, D)
        elif element_type == "SECTOR_SOLID":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = SectorSolidGeometry.from_nodes(center, coords)
            ke = sector_solid_stiffness(geometry, D)
        elif element_type == "ANNULAR_SECTOR":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorGeometry.from_nodes(center, *coords)
            ke = annular_sector_stiffness(geometry, D, thickness)
        elif element_type == "ANNULAR_SECTOR_TRIG":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorTrigGeometry.from_nodes(center, coords)
            ke = annular_sector_trig_stiffness(geometry, coords, D, thickness)
        elif element_type == "DISK_SECTOR_TRIG":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = DiskSectorTrigGeometry.from_nodes(center, coords)
            ke = disk_sector_trig_stiffness(geometry, coords, D, thickness)
        elif element_type == "SECTOR":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = SectorGeometry.from_nodes(center, coords[1], coords[2])
            ke = sector_stiffness(geometry, D, thickness)
        elif element_type == "H8":
            ke = h8_stiffness(coords, D)
        elif element_type == "H20":
            ke = h20_stiffness(coords, D)
        elif len(conn) == 3:
            ke = cst_stiffness(coords, D, thickness)
        elif len(conn) == 4:
            ke = q4_stiffness(coords, D, thickness)
        else:
            raise ValueError(f"Unsupported element with {len(conn)} nodes")

        dofs = element_dofs(conn, dofs_per_node)
        for a, ia in enumerate(dofs):
            for b, ib in enumerate(dofs):
                K[ia, ib] += ke[a, b]

    return K.tocsr()


def _elliptic_geometry_from_mesh(
    mesh: Mesh,
    element_index: int,
) -> HomotheticEllipticSectorTrigSolidGeometry:
    center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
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


def solve_dirichlet(
    K: csr_matrix,
    loads: np.ndarray,
    prescribed: Mapping[int, float],
) -> FEMResult:
    """Solve K u = f with prescribed displacement DOFs."""

    n = K.shape[0]
    if K.shape != (n, n):
        raise ValueError("K must be square")
    f = np.asarray(loads, dtype=float).reshape(n)

    fixed = np.array(sorted(prescribed), dtype=int)
    if fixed.size and (fixed.min() < 0 or fixed.max() >= n):
        raise ValueError("prescribed contains an out-of-range DOF")

    u = np.zeros(n, dtype=float)
    for dof in fixed:
        u[dof] = float(prescribed[int(dof)])

    mask = np.ones(n, dtype=bool)
    mask[fixed] = False
    free = np.nonzero(mask)[0]

    rhs = f[free]
    if fixed.size:
        rhs = rhs - K[free][:, fixed] @ u[fixed]

    if free.size:
        u[free] = spsolve(K[free][:, free], rhs)

    reactions = K @ u - f
    return FEMResult(
        displacement=u,
        reactions=np.asarray(reactions, dtype=float),
        fixed_dofs=fixed,
        free_dofs=free,
    )
