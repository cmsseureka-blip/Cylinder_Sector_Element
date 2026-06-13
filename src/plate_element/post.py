from __future__ import annotations

import numpy as np

from .elements import cst_strain, q4_strain
from .hexahedron import h8_strain, h20_strain
from .mesh import Mesh
from .sector import (
    AnnularSectorGeometry,
    AnnularSectorTrigGeometry,
    SectorGeometry,
    annular_sector_strain,
    annular_sector_trig_strain,
    sector_strain,
)
from .solid import (
    AnnularSectorSolidGeometry,
    AnnularSectorTrig18SolidGeometry,
    AnnularSectorTrigSolidGeometry,
    HomotheticEllipticSectorTrigSolidGeometry,
    SectorSolidGeometry,
    annular_sector_solid_strain,
    annular_sector_trig18_solid_strain,
    annular_sector_trig_solid_strain,
    homothetic_elliptic_sector_trig_solid_strain,
    sector_solid_strain,
)
from .solver import element_dofs


def von_mises_plane_stress(stress: np.ndarray) -> np.ndarray:
    """Return von Mises stress for plane stress states [sx, sy, txy]."""

    s = np.asarray(stress, dtype=float)
    sx = s[..., 0]
    sy = s[..., 1]
    txy = s[..., 2]
    return np.sqrt(sx * sx - sx * sy + sy * sy + 3.0 * txy * txy)


def von_mises_3d(stress: np.ndarray) -> np.ndarray:
    """Return von Mises stress for [sx, sy, sz, txy, tyz, tzx]."""

    s = np.asarray(stress, dtype=float)
    sx = s[..., 0]
    sy = s[..., 1]
    sz = s[..., 2]
    txy = s[..., 3]
    tyz = s[..., 4]
    tzx = s[..., 5]
    return np.sqrt(
        0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
        + 3.0 * (txy * txy + tyz * tyz + tzx * tzx)
    )


def element_results(mesh: Mesh, displacement: np.ndarray, D: np.ndarray) -> dict[str, np.ndarray]:
    """Compute element-center strain, stress, and von Mises stress."""

    u = np.asarray(displacement, dtype=float)
    strains = []
    stresses = []

    for element_index, conn in enumerate(mesh.elements):
        coords = mesh.nodes[conn]
        ue = u[element_dofs(conn, mesh.dofs_per_node)]
        element_type = mesh.element_type.upper()
        if element_type == "ANNULAR_SECTOR_SOLID":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorSolidGeometry.from_nodes(center, coords)
            strain = annular_sector_solid_strain(0.5, 0.5, 0.5, geometry, ue)
        elif element_type == "ANNULAR_SECTOR_TRIG_SOLID":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
            strain = annular_sector_trig_solid_strain(0.5, 0.5, 0.5, geometry, coords, ue)
        elif element_type == "ANNULAR_SECTOR_TRIG18_SOLID":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorTrig18SolidGeometry.from_nodes(center, coords)
            strain = annular_sector_trig18_solid_strain(0.5, 0.5, 0.5, geometry, coords, ue)
        elif element_type == "HOMOTHETIC_ELLIPTIC_SECTOR_TRIG_SOLID":
            geometry = _elliptic_geometry_from_mesh(mesh, element_index)
            strain = homothetic_elliptic_sector_trig_solid_strain(0.5, 0.5, 0.5, geometry, ue)
        elif element_type == "SECTOR_SOLID":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = SectorSolidGeometry.from_nodes(center, coords)
            strain = sector_solid_strain(2.0 / 3.0, 0.5, 0.5, geometry, ue)
        elif element_type == "H8":
            strain = h8_strain(coords, ue, 0.0, 0.0, 0.0)
        elif element_type == "H20":
            strain = h20_strain(coords, ue, 0.0, 0.0, 0.0)
        elif element_type == "ANNULAR_SECTOR":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorGeometry.from_nodes(center, *coords)
            strain = annular_sector_strain(0.5, 0.5, geometry, ue)
        elif element_type == "ANNULAR_SECTOR_TRIG":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = AnnularSectorTrigGeometry.from_nodes(center, coords)
            strain = annular_sector_trig_strain(0.5, 0.5, geometry, coords, ue)
        elif element_type == "SECTOR":
            center = np.asarray(mesh.metadata.get("center"), dtype=float).reshape(2)
            geometry = SectorGeometry.from_nodes(center, coords[1], coords[2])
            strain = sector_strain(2.0 / 3.0, 0.5, geometry, ue)
        elif len(conn) == 3:
            strain = cst_strain(coords, ue)
        elif len(conn) == 4:
            strain = q4_strain(coords, ue, 0.0, 0.0)
        else:
            raise ValueError(f"Unsupported element with {len(conn)} nodes")
        stress = D @ strain
        strains.append(strain)
        stresses.append(stress)

    strain_array = np.asarray(strains, dtype=float)
    stress_array = np.asarray(stresses, dtype=float)
    return {
        "strain": strain_array,
        "stress": stress_array,
        "von_mises": (
            von_mises_3d(stress_array)
            if stress_array.shape[1] == 6
            else von_mises_plane_stress(stress_array)
        ),
    }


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
