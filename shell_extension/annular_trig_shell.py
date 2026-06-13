from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix, lil_matrix

from plate_element.material import plane_stress_matrix
from plate_element.mesh import Mesh, annular_sector_trig_mesh
from plate_element.sector import (
    AnnularSectorTrigGeometry,
    annular_sector_trig_shape_functions,
    annular_sector_trig_shape_gradients,
)
from plate_element.solver import element_dofs


SHELL_DOFS_PER_NODE = 5
SHELL_ELEMENT_TYPE = "ANNULAR_SECTOR_TRIG_SHELL"


@dataclass(frozen=True)
class MindlinShellMaterial:
    """Isotropic Reissner-Mindlin shell section constants.

    The nodal DOF order is [u, v, w, beta_x, beta_y].  beta_x and beta_y are
    director rotations used in gamma_xz = dw/dx + beta_x and
    gamma_yz = dw/dy + beta_y.
    """

    young_modulus: float
    poisson_ratio: float
    thickness: float
    shear_correction: float = 5.0 / 6.0

    def __post_init__(self) -> None:
        if self.young_modulus <= 0.0:
            raise ValueError("young_modulus must be positive")
        if not (-1.0 < self.poisson_ratio < 0.5):
            raise ValueError("poisson_ratio must satisfy -1 < nu < 0.5")
        if self.thickness <= 0.0:
            raise ValueError("thickness must be positive")
        if self.shear_correction <= 0.0:
            raise ValueError("shear_correction must be positive")

    @property
    def membrane_matrix(self) -> np.ndarray:
        """Return membrane section stiffness for [ex, ey, gamma_xy]."""

        return self.thickness * plane_stress_matrix(
            self.young_modulus,
            self.poisson_ratio,
        )

    @property
    def bending_matrix(self) -> np.ndarray:
        """Return bending section stiffness for [kx, ky, kxy]."""

        return (self.thickness**3 / 12.0) * plane_stress_matrix(
            self.young_modulus,
            self.poisson_ratio,
        )

    @property
    def shear_matrix(self) -> np.ndarray:
        """Return transverse shear section stiffness for [gamma_xz, gamma_yz]."""

        shear_modulus = self.young_modulus / (2.0 * (1.0 + self.poisson_ratio))
        return self.shear_correction * shear_modulus * self.thickness * np.eye(2)


@dataclass(frozen=True)
class AnnularSectorTrigShellGeometry:
    """Mid-surface geometry for a 6-node trigonometric annular sector shell."""

    center: tuple[float, float]
    inner_radius: float
    outer_radius: float
    theta_start: float
    theta_end: float

    @classmethod
    def from_nodes(
        cls,
        center: np.ndarray,
        nodes: np.ndarray,
        *,
        radius_tolerance: float = 1e-10,
        angle_tolerance: float = 1e-10,
    ) -> "AnnularSectorTrigShellGeometry":
        xy = np.asarray(nodes, dtype=float)
        if xy.shape == (6, 3):
            xy = xy[:, :2]
        if xy.shape != (6, 2):
            raise ValueError("shell sector nodes must have shape (6, 2) or (6, 3)")
        geometry = AnnularSectorTrigGeometry.from_nodes(
            center,
            xy,
            radius_tolerance=radius_tolerance,
            angle_tolerance=angle_tolerance,
        )
        return cls(
            center=geometry.center,
            inner_radius=geometry.inner_radius,
            outer_radius=geometry.outer_radius,
            theta_start=geometry.theta_start,
            theta_end=geometry.theta_end,
        )

    @property
    def angle(self) -> float:
        return self.theta_end - self.theta_start


@dataclass(frozen=True)
class ShellBMatrices:
    membrane: np.ndarray
    bending: np.ndarray
    shear: np.ndarray
    det_jacobian: float


@dataclass(frozen=True)
class ShellStrains:
    membrane: np.ndarray
    curvature: np.ndarray
    shear: np.ndarray


@dataclass(frozen=True)
class ShellResultants:
    membrane_force: np.ndarray
    bending_moment: np.ndarray
    shear_force: np.ndarray


def annular_sector_trig_shell_shape_functions(
    r: np.ndarray,
    s: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Return the 6 trigonometric annular sector shell shape functions."""

    return annular_sector_trig_shape_functions(r, s, angle)


def annular_sector_trig_shell_B_matrices(
    r: float,
    s: float,
    geometry: AnnularSectorTrigShellGeometry,
    coords: np.ndarray,
) -> ShellBMatrices:
    """Return membrane, bending, and transverse-shear B matrices."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape == (6, 3):
        xy = xy[:, :2]
    if xy.shape != (6, 2):
        raise ValueError("shell sector coordinates must have shape (6, 2) or (6, 3)")

    N = annular_sector_trig_shape_functions(float(r), float(s), geometry.angle).reshape(6)
    dN_dnatural = annular_sector_trig_shape_gradients(float(r), float(s), geometry.angle)
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("trig shell sector mapping has non-positive Jacobian")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    dN_dx = dN_dxy[0]
    dN_dy = dN_dxy[1]

    node_count = 6
    columns = SHELL_DOFS_PER_NODE * node_count
    membrane = np.zeros((3, columns), dtype=float)
    bending = np.zeros((3, columns), dtype=float)
    shear = np.zeros((2, columns), dtype=float)

    membrane[0, 0::SHELL_DOFS_PER_NODE] = dN_dx
    membrane[1, 1::SHELL_DOFS_PER_NODE] = dN_dy
    membrane[2, 0::SHELL_DOFS_PER_NODE] = dN_dy
    membrane[2, 1::SHELL_DOFS_PER_NODE] = dN_dx

    bending[0, 3::SHELL_DOFS_PER_NODE] = dN_dx
    bending[1, 4::SHELL_DOFS_PER_NODE] = dN_dy
    bending[2, 3::SHELL_DOFS_PER_NODE] = dN_dy
    bending[2, 4::SHELL_DOFS_PER_NODE] = dN_dx

    shear[0, 2::SHELL_DOFS_PER_NODE] = dN_dx
    shear[0, 3::SHELL_DOFS_PER_NODE] = N
    shear[1, 2::SHELL_DOFS_PER_NODE] = dN_dy
    shear[1, 4::SHELL_DOFS_PER_NODE] = N

    return ShellBMatrices(
        membrane=membrane,
        bending=bending,
        shear=shear,
        det_jacobian=detJ,
    )


def annular_sector_trig_shell_stiffness(
    geometry: AnnularSectorTrigShellGeometry,
    coords: np.ndarray,
    material: MindlinShellMaterial,
    quadrature_order: int = 4,
    shear_quadrature_order: int = 2,
    shear_treatment: str = "projected_stabilized",
    shear_stabilization: float = 0.005,
) -> np.ndarray:
    """Return the 30x30 Reissner-Mindlin shell stiffness matrix."""

    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")
    if shear_quadrature_order < 1:
        raise ValueError("shear_quadrature_order must be at least 1")
    treatment = shear_treatment.lower()
    if treatment not in {"full", "projected", "projected_stabilized", "mitc"}:
        raise ValueError(
            "shear_treatment must be full, projected, projected_stabilized, or mitc"
        )
    if not (0.0 <= shear_stabilization <= 1.0):
        raise ValueError("shear_stabilization must lie in [0, 1]")

    ke = np.zeros((30, 30), dtype=float)
    points, weights = _unit_gauss(quadrature_order)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            B = annular_sector_trig_shell_B_matrices(float(r), float(s), geometry, coords)
            weight = wr * ws * B.det_jacobian
            ke += weight * (
                B.membrane.T @ material.membrane_matrix @ B.membrane
                + B.bending.T @ material.bending_matrix @ B.bending
            )

    if treatment == "full":
        ke += _full_shear_stiffness(
            geometry,
            coords,
            material,
            shear_quadrature_order,
        )
    elif treatment == "mitc":
        ke += _mitc_shear_stiffness(
            geometry,
            coords,
            material,
            shear_quadrature_order,
        )
    else:
        projected, full = _projected_and_full_shear_stiffness(
            geometry,
            coords,
            material,
            shear_quadrature_order,
        )
        if treatment == "projected":
            ke += projected
        else:
            ke += projected + shear_stabilization * (full - projected)
    return ke


def annular_sector_trig_shell_strains(
    r: float,
    s: float,
    geometry: AnnularSectorTrigShellGeometry,
    coords: np.ndarray,
    element_u: np.ndarray,
) -> ShellStrains:
    """Return membrane strain, curvature, and transverse shear strain."""

    B = annular_sector_trig_shell_B_matrices(r, s, geometry, coords)
    u = np.asarray(element_u, dtype=float).reshape(30)
    return ShellStrains(
        membrane=B.membrane @ u,
        curvature=B.bending @ u,
        shear=B.shear @ u,
    )


def annular_sector_trig_shell_resultants(
    strains: ShellStrains,
    material: MindlinShellMaterial,
) -> ShellResultants:
    """Return membrane forces, bending moments, and transverse shear forces."""

    return ShellResultants(
        membrane_force=material.membrane_matrix @ strains.membrane,
        bending_moment=material.bending_matrix @ strains.curvature,
        shear_force=material.shear_matrix @ strains.shear,
    )


def annular_sector_trig_shell_mesh(
    inner_radius: float,
    outer_radius: float,
    radial_divisions: int = 4,
    angular_divisions: int = 16,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
) -> Mesh:
    """Create a 6-node trigonometric annular sector shell mid-surface mesh."""

    base = annular_sector_trig_mesh(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        radial_divisions=radial_divisions,
        angular_divisions=angular_divisions,
        theta_start=theta_start,
        theta_end=theta_end,
        center=center,
    )
    return Mesh(
        nodes=base.nodes,
        elements=base.elements,
        element_type=SHELL_ELEMENT_TYPE,
        node_sets=base.node_sets,
        metadata=base.metadata,
        dofs_per_node=SHELL_DOFS_PER_NODE,
    )


def assemble_shell_stiffness(
    mesh: Mesh,
    material: MindlinShellMaterial,
    quadrature_order: int = 4,
    shear_quadrature_order: int = 2,
    shear_treatment: str = "projected_stabilized",
    shear_stabilization: float = 0.005,
) -> csr_matrix:
    """Assemble global stiffness for supported shell-extension meshes."""

    if int(mesh.dofs_per_node) != SHELL_DOFS_PER_NODE:
        raise ValueError("shell meshes must use 5 dofs per node")

    element_type = mesh.element_type.upper()
    if element_type != SHELL_ELEMENT_TYPE:
        raise ValueError(f"Unsupported shell element type: {mesh.element_type}")

    ndof = SHELL_DOFS_PER_NODE * len(mesh.nodes)
    K = lil_matrix((ndof, ndof), dtype=float)
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigShellGeometry.from_nodes(center, coords)
        ke = annular_sector_trig_shell_stiffness(
            geometry,
            coords,
            material,
            quadrature_order=quadrature_order,
            shear_quadrature_order=shear_quadrature_order,
            shear_treatment=shear_treatment,
            shear_stabilization=shear_stabilization,
        )
        dofs = element_dofs(conn, SHELL_DOFS_PER_NODE)
        for a, ia in enumerate(dofs):
            for b, ib in enumerate(dofs):
                K[ia, ib] += ke[a, b]

    return K.tocsr()


def transverse_pressure_load(
    mesh: Mesh,
    pressure: float,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return nodal loads for a uniform pressure in the positive w direction."""

    if pressure < 0.0:
        raise ValueError("pressure must be non-negative")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")
    if mesh.element_type.upper() != SHELL_ELEMENT_TYPE:
        raise ValueError(f"Unsupported shell element type: {mesh.element_type}")
    if int(mesh.dofs_per_node) != SHELL_DOFS_PER_NODE:
        raise ValueError("shell meshes must use 5 dofs per node")

    loads = np.zeros(SHELL_DOFS_PER_NODE * len(mesh.nodes), dtype=float)
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    points, weights = _unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigShellGeometry.from_nodes(center, coords)
        local_w = np.zeros(6, dtype=float)
        for r, wr in zip(points, weights):
            for s, ws in zip(points, weights):
                N = annular_sector_trig_shell_shape_functions(r, s, geometry.angle).reshape(6)
                B = annular_sector_trig_shell_B_matrices(float(r), float(s), geometry, coords)
                local_w += pressure * wr * ws * B.det_jacobian * N
        for local_id, node_id in enumerate(conn):
            loads[SHELL_DOFS_PER_NODE * int(node_id) + 2] += local_w[local_id]

    return loads


def variable_transverse_pressure_load(
    mesh: Mesh,
    pressure_function,
    quadrature_order: int = 4,
) -> np.ndarray:
    """Return nodal loads for pressure p(x, y) in the positive w direction."""

    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")
    if mesh.element_type.upper() != SHELL_ELEMENT_TYPE:
        raise ValueError(f"Unsupported shell element type: {mesh.element_type}")
    if int(mesh.dofs_per_node) != SHELL_DOFS_PER_NODE:
        raise ValueError("shell meshes must use 5 dofs per node")

    loads = np.zeros(SHELL_DOFS_PER_NODE * len(mesh.nodes), dtype=float)
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    points, weights = _unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigShellGeometry.from_nodes(center, coords)
        local_w = np.zeros(6, dtype=float)
        for r, wr in zip(points, weights):
            for s, ws in zip(points, weights):
                N = annular_sector_trig_shell_shape_functions(r, s, geometry.angle).reshape(6)
                xy = N @ coords[:, :2]
                pressure = float(pressure_function(float(xy[0]), float(xy[1])))
                B = annular_sector_trig_shell_B_matrices(float(r), float(s), geometry, coords)
                local_w += pressure * wr * ws * B.det_jacobian * N
        for local_id, node_id in enumerate(conn):
            loads[SHELL_DOFS_PER_NODE * int(node_id) + 2] += local_w[local_id]

    return loads


def shell_element_results(
    mesh: Mesh,
    displacement: np.ndarray,
    material: MindlinShellMaterial,
    r: float = 0.5,
    s: float = 0.5,
) -> dict[str, np.ndarray]:
    """Evaluate shell strains and resultants at one natural point per element."""

    if mesh.element_type.upper() != SHELL_ELEMENT_TYPE:
        raise ValueError(f"Unsupported shell element type: {mesh.element_type}")

    u = np.asarray(displacement, dtype=float)
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    membranes = []
    curvatures = []
    shears = []
    membrane_forces = []
    bending_moments = []
    shear_forces = []

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigShellGeometry.from_nodes(center, coords)
        dofs = element_dofs(conn, SHELL_DOFS_PER_NODE)
        strains = annular_sector_trig_shell_strains(r, s, geometry, coords, u[dofs])
        resultants = annular_sector_trig_shell_resultants(strains, material)
        membranes.append(strains.membrane)
        curvatures.append(strains.curvature)
        shears.append(strains.shear)
        membrane_forces.append(resultants.membrane_force)
        bending_moments.append(resultants.bending_moment)
        shear_forces.append(resultants.shear_force)

    return {
        "membrane_strain": np.asarray(membranes, dtype=float),
        "curvature": np.asarray(curvatures, dtype=float),
        "shear_strain": np.asarray(shears, dtype=float),
        "membrane_force": np.asarray(membrane_forces, dtype=float),
        "bending_moment": np.asarray(bending_moments, dtype=float),
        "shear_force": np.asarray(shear_forces, dtype=float),
    }


def _unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def _full_shear_stiffness(
    geometry: AnnularSectorTrigShellGeometry,
    coords: np.ndarray,
    material: MindlinShellMaterial,
    quadrature_order: int,
) -> np.ndarray:
    points, weights = _unit_gauss(quadrature_order)
    stiffness = np.zeros((30, 30), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            B = annular_sector_trig_shell_B_matrices(float(r), float(s), geometry, coords)
            stiffness += wr * ws * B.det_jacobian * (
                B.shear.T @ material.shear_matrix @ B.shear
            )
    return stiffness


def _natural_jacobian_matrix(
    r: float,
    s: float,
    geometry: AnnularSectorTrigShellGeometry,
    coords: np.ndarray,
) -> np.ndarray:
    xy = np.asarray(coords, dtype=float)
    if xy.shape == (6, 3):
        xy = xy[:, :2]
    dN_dnatural = annular_sector_trig_shape_gradients(float(r), float(s), geometry.angle)
    return xy.T @ dN_dnatural.T


def _covariant_shear_B_matrix(
    r: float,
    s: float,
    geometry: AnnularSectorTrigShellGeometry,
    coords: np.ndarray,
) -> np.ndarray:
    """Return B for natural covariant shear components [gamma_r, gamma_s]."""

    B = annular_sector_trig_shell_B_matrices(float(r), float(s), geometry, coords)
    J = _natural_jacobian_matrix(float(r), float(s), geometry, coords)
    return J.T @ B.shear


def _angular_tying_shape_values(s: float, angle: float) -> np.ndarray:
    values = annular_sector_trig_shape_functions(0.0, float(s), angle).reshape(6)
    return values[[0, 2, 4]]


def _mitc_assumed_shear_B_matrix(
    r: float,
    s: float,
    geometry: AnnularSectorTrigShellGeometry,
    coords: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return an MITC-style assumed transverse-shear B matrix.

    The assumed field is built in covariant natural shear components.  The
    radial component is tied at the middle radius over the three angular tying
    points.  The circumferential component is tied at the six element nodes so
    that constant Cartesian shear fields are retained on the annular mapping.
    """

    rr = float(r)
    ss = float(s)
    angle = geometry.angle
    psi = _angular_tying_shape_values(ss, angle)
    radial_l = np.array([1.0 - rr, rr], dtype=float)

    assumed_covariant = np.zeros((2, 30), dtype=float)
    for weight, tying_s in zip(psi, [0.0, 0.5, 1.0]):
        assumed_covariant[0] += weight * _covariant_shear_B_matrix(
            0.5,
            tying_s,
            geometry,
            coords,
        )[0]

    for radial_weight, tying_r in zip(radial_l, [0.0, 1.0]):
        for angular_weight, tying_s in zip(psi, [0.0, 0.5, 1.0]):
            assumed_covariant[1] += radial_weight * angular_weight * _covariant_shear_B_matrix(
                tying_r,
                tying_s,
                geometry,
                coords,
            )[1]

    J = _natural_jacobian_matrix(rr, ss, geometry, coords)
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("trig shell sector mapping has non-positive Jacobian")
    return np.linalg.solve(J.T, assumed_covariant), detJ


def _mitc_shear_stiffness(
    geometry: AnnularSectorTrigShellGeometry,
    coords: np.ndarray,
    material: MindlinShellMaterial,
    quadrature_order: int,
) -> np.ndarray:
    points, weights = _unit_gauss(quadrature_order)
    stiffness = np.zeros((30, 30), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            shear_B, detJ = _mitc_assumed_shear_B_matrix(float(r), float(s), geometry, coords)
            stiffness += wr * ws * detJ * (shear_B.T @ material.shear_matrix @ shear_B)
    return stiffness


def _projected_and_full_shear_stiffness(
    geometry: AnnularSectorTrigShellGeometry,
    coords: np.ndarray,
    material: MindlinShellMaterial,
    quadrature_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return constant-projected and full transverse-shear stiffness matrices."""

    points, weights = _unit_gauss(quadrature_order)
    area = 0.0
    shear_integral = np.zeros((2, 30), dtype=float)
    full = np.zeros((30, 30), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            B = annular_sector_trig_shell_B_matrices(float(r), float(s), geometry, coords)
            weight = wr * ws * B.det_jacobian
            area += weight
            shear_integral += weight * B.shear
            full += weight * (B.shear.T @ material.shear_matrix @ B.shear)

    if area <= 0.0:
        raise ValueError("shell element has non-positive projected shear area")
    projected_B = shear_integral / area
    projected = area * (projected_B.T @ material.shear_matrix @ projected_B)
    return projected, full
