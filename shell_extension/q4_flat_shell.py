from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix, lil_matrix

from plate_element.mesh import Mesh, q4_annular_sector_mesh
from plate_element.solver import element_dofs

from .annular_trig_shell import MindlinShellMaterial, ShellBMatrices, ShellStrains


Q4_FLAT_SHELL_ELEMENT_TYPE = "Q4_FLAT_SHELL"
Q4_FLAT_SHELL_DOFS_PER_NODE = 5


@dataclass(frozen=True)
class Q4FlatShellResultants:
    membrane_force: np.ndarray
    bending_moment: np.ndarray
    shear_force: np.ndarray


def q4_shell_shape_functions(xi: float, eta: float) -> np.ndarray:
    """Return bilinear Q4 shape functions on [-1, 1]^2."""

    return 0.25 * np.array(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ],
        dtype=float,
    )


def q4_shell_shape_gradients(xi: float, eta: float) -> np.ndarray:
    """Return dN/dxi and dN/deta as a 2x4 matrix."""

    return 0.25 * np.array(
        [
            [-(1.0 - eta), 1.0 - eta, 1.0 + eta, -(1.0 + eta)],
            [-(1.0 - xi), -(1.0 + xi), 1.0 + xi, 1.0 - xi],
        ],
        dtype=float,
    )


def q4_flat_shell_B_matrices(xi: float, eta: float, coords: np.ndarray) -> ShellBMatrices:
    """Return membrane, bending, and shear B matrices for a straight-edged Q4 shell."""

    xy = np.asarray(coords, dtype=float)
    if xy.shape == (4, 3):
        xy = xy[:, :2]
    if xy.shape != (4, 2):
        raise ValueError("Q4 flat shell coordinates must have shape (4, 2) or (4, 3)")

    N = q4_shell_shape_functions(float(xi), float(eta))
    dN_dnatural = q4_shell_shape_gradients(float(xi), float(eta))
    J = xy.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 1.0e-14:
        raise ValueError("Q4 flat shell mapping has non-positive Jacobian")

    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    dN_dx = dN_dxy[0]
    dN_dy = dN_dxy[1]

    columns = Q4_FLAT_SHELL_DOFS_PER_NODE * 4
    membrane = np.zeros((3, columns), dtype=float)
    bending = np.zeros((3, columns), dtype=float)
    shear = np.zeros((2, columns), dtype=float)

    membrane[0, 0::5] = dN_dx
    membrane[1, 1::5] = dN_dy
    membrane[2, 0::5] = dN_dy
    membrane[2, 1::5] = dN_dx

    bending[0, 3::5] = dN_dx
    bending[1, 4::5] = dN_dy
    bending[2, 3::5] = dN_dy
    bending[2, 4::5] = dN_dx

    shear[0, 2::5] = dN_dx
    shear[0, 3::5] = N
    shear[1, 2::5] = dN_dy
    shear[1, 4::5] = N

    return ShellBMatrices(
        membrane=membrane,
        bending=bending,
        shear=shear,
        det_jacobian=detJ,
    )


def q4_flat_shell_stiffness(
    coords: np.ndarray,
    material: MindlinShellMaterial,
    quadrature_order: int = 2,
    shear_quadrature_order: int = 2,
    shear_treatment: str = "projected_stabilized",
    shear_stabilization: float = 0.005,
) -> np.ndarray:
    """Return the 20x20 flat Q4 Reissner-Mindlin shell stiffness matrix."""

    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")
    if shear_quadrature_order < 1:
        raise ValueError("shear_quadrature_order must be at least 1")
    treatment = shear_treatment.lower()
    if treatment not in {"full", "projected", "projected_stabilized"}:
        raise ValueError("shear_treatment must be full, projected, or projected_stabilized")
    if not (0.0 <= shear_stabilization <= 1.0):
        raise ValueError("shear_stabilization must lie in [0, 1]")

    ke = np.zeros((20, 20), dtype=float)
    points, weights = leggauss(quadrature_order)
    for xi, wx in zip(points, weights):
        for eta, wy in zip(points, weights):
            B = q4_flat_shell_B_matrices(float(xi), float(eta), coords)
            weight = wx * wy * B.det_jacobian
            ke += weight * (
                B.membrane.T @ material.membrane_matrix @ B.membrane
                + B.bending.T @ material.bending_matrix @ B.bending
            )

    if treatment == "full":
        ke += _q4_full_shear_stiffness(coords, material, shear_quadrature_order)
    else:
        projected, full = _q4_projected_and_full_shear_stiffness(
            coords,
            material,
            shear_quadrature_order,
        )
        if treatment == "projected":
            ke += projected
        else:
            ke += projected + shear_stabilization * (full - projected)
    return ke


def q4_flat_shell_strains(
    xi: float,
    eta: float,
    coords: np.ndarray,
    element_u: np.ndarray,
) -> ShellStrains:
    """Return membrane strain, curvature, and transverse shear strain."""

    B = q4_flat_shell_B_matrices(xi, eta, coords)
    u = np.asarray(element_u, dtype=float).reshape(20)
    return ShellStrains(
        membrane=B.membrane @ u,
        curvature=B.bending @ u,
        shear=B.shear @ u,
    )


def q4_flat_shell_mesh(
    inner_radius: float,
    outer_radius: float,
    radial_divisions: int = 4,
    angular_divisions: int = 16,
    theta_start: float = 0.0,
    theta_end: float = 2.0 * np.pi,
    center: tuple[float, float] = (0.0, 0.0),
) -> Mesh:
    """Create a straight-edged Q4 annular sector shell mesh."""

    base = q4_annular_sector_mesh(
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
        element_type=Q4_FLAT_SHELL_ELEMENT_TYPE,
        node_sets=base.node_sets,
        metadata=base.metadata,
        dofs_per_node=Q4_FLAT_SHELL_DOFS_PER_NODE,
    )


def assemble_q4_flat_shell_stiffness(
    mesh: Mesh,
    material: MindlinShellMaterial,
    quadrature_order: int = 2,
    shear_quadrature_order: int = 2,
    shear_treatment: str = "projected_stabilized",
    shear_stabilization: float = 0.005,
) -> csr_matrix:
    """Assemble global stiffness for straight-edged Q4 flat shell meshes."""

    if int(mesh.dofs_per_node) != Q4_FLAT_SHELL_DOFS_PER_NODE:
        raise ValueError("Q4 flat shell meshes must use 5 dofs per node")
    if mesh.element_type.upper() != Q4_FLAT_SHELL_ELEMENT_TYPE:
        raise ValueError(f"Unsupported Q4 flat shell element type: {mesh.element_type}")

    ndof = Q4_FLAT_SHELL_DOFS_PER_NODE * len(mesh.nodes)
    K = lil_matrix((ndof, ndof), dtype=float)
    for conn in mesh.elements:
        ke = q4_flat_shell_stiffness(
            mesh.nodes[conn],
            material,
            quadrature_order=quadrature_order,
            shear_quadrature_order=shear_quadrature_order,
            shear_treatment=shear_treatment,
            shear_stabilization=shear_stabilization,
        )
        dofs = element_dofs(conn, Q4_FLAT_SHELL_DOFS_PER_NODE)
        for a, ia in enumerate(dofs):
            for b, ib in enumerate(dofs):
                K[ia, ib] += ke[a, b]
    return K.tocsr()


def q4_transverse_pressure_load(
    mesh: Mesh,
    pressure: float,
    quadrature_order: int = 2,
) -> np.ndarray:
    """Return nodal loads for uniform pressure in the positive w direction."""

    if pressure < 0.0:
        raise ValueError("pressure must be non-negative")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least 1")
    if mesh.element_type.upper() != Q4_FLAT_SHELL_ELEMENT_TYPE:
        raise ValueError(f"Unsupported Q4 flat shell element type: {mesh.element_type}")
    if int(mesh.dofs_per_node) != Q4_FLAT_SHELL_DOFS_PER_NODE:
        raise ValueError("Q4 flat shell meshes must use 5 dofs per node")

    loads = np.zeros(Q4_FLAT_SHELL_DOFS_PER_NODE * len(mesh.nodes), dtype=float)
    points, weights = leggauss(quadrature_order)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        local_w = np.zeros(4, dtype=float)
        for xi, wx in zip(points, weights):
            for eta, wy in zip(points, weights):
                N = q4_shell_shape_functions(float(xi), float(eta))
                B = q4_flat_shell_B_matrices(float(xi), float(eta), coords)
                local_w += pressure * wx * wy * B.det_jacobian * N
        for local_id, node_id in enumerate(conn):
            loads[Q4_FLAT_SHELL_DOFS_PER_NODE * int(node_id) + 2] += local_w[local_id]
    return loads


def _q4_full_shear_stiffness(
    coords: np.ndarray,
    material: MindlinShellMaterial,
    quadrature_order: int,
) -> np.ndarray:
    points, weights = leggauss(quadrature_order)
    stiffness = np.zeros((20, 20), dtype=float)
    for xi, wx in zip(points, weights):
        for eta, wy in zip(points, weights):
            B = q4_flat_shell_B_matrices(float(xi), float(eta), coords)
            stiffness += wx * wy * B.det_jacobian * (
                B.shear.T @ material.shear_matrix @ B.shear
            )
    return stiffness


def _q4_projected_and_full_shear_stiffness(
    coords: np.ndarray,
    material: MindlinShellMaterial,
    quadrature_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(quadrature_order)
    area = 0.0
    shear_integral = np.zeros((2, 20), dtype=float)
    full = np.zeros((20, 20), dtype=float)
    for xi, wx in zip(points, weights):
        for eta, wy in zip(points, weights):
            B = q4_flat_shell_B_matrices(float(xi), float(eta), coords)
            weight = wx * wy * B.det_jacobian
            area += weight
            shear_integral += weight * B.shear
            full += weight * (B.shear.T @ material.shear_matrix @ B.shear)
    if area <= 0.0:
        raise ValueError("Q4 flat shell has non-positive projected shear area")
    projected_B = shear_integral / area
    projected = area * (projected_B.T @ material.shear_matrix @ projected_B)
    return projected, full
