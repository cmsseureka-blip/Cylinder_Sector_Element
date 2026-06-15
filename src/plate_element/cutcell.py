from __future__ import annotations

import numpy as np

from .elements import cst_B_matrix, cst_stiffness


def polygon_area(coords: np.ndarray) -> float:
    xy = np.asarray(coords, dtype=float)
    x = xy[:, 0]
    y = xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_centroid(coords: np.ndarray) -> np.ndarray:
    xy = np.asarray(coords, dtype=float)
    area = polygon_area(xy)
    if abs(area) <= 1.0e-14:
        return np.mean(xy, axis=0)
    x = xy[:, 0]
    y = xy[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    cx = np.sum((x + np.roll(x, -1)) * cross) / (6.0 * area)
    cy = np.sum((y + np.roll(y, -1)) * cross) / (6.0 * area)
    return np.array([cx, cy], dtype=float)


def orient_counterclockwise(coords: np.ndarray) -> np.ndarray:
    xy = np.asarray(coords, dtype=float)
    if polygon_area(xy) < 0.0:
        return xy[::-1].copy()
    return xy.copy()


def polygon_cut_cell_stiffness(
    coords: np.ndarray,
    D: np.ndarray,
    thickness: float = 1.0,
) -> np.ndarray:
    """Return condensed stiffness for a polygonal cut cell.

    A temporary internal centroid node is introduced, the polygon is
    triangulated into CST subcells, and the centroid DOFs are statically
    condensed. This is a diagnostic cut-cell stiffness: it preserves affine
    displacement fields over the polygonal approximation and keeps only the
    external polygon nodes in the global system.
    """

    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    original = np.asarray(coords, dtype=float)
    if polygon_area(original) < 0.0:
        order = np.arange(len(original), dtype=int)[::-1]
        xy = original[order]
    else:
        order = np.arange(len(original), dtype=int)
        xy = original.copy()
    n = len(xy)
    if n < 3:
        raise ValueError("cut cell must have at least three nodes")

    centroid = polygon_centroid(xy)
    local = np.vstack([xy, centroid])
    full = np.zeros((2 * (n + 1), 2 * (n + 1)), dtype=float)
    center = n
    for i in range(n):
        tri_nodes = (i, (i + 1) % n, center)
        tri_coords = local[list(tri_nodes)]
        _, area = cst_B_matrix(tri_coords)
        if abs(area) <= 1.0e-14:
            continue
        ke = cst_stiffness(tri_coords, D, thickness)
        dofs = np.array(
            [
                2 * tri_nodes[0],
                2 * tri_nodes[0] + 1,
                2 * tri_nodes[1],
                2 * tri_nodes[1] + 1,
                2 * tri_nodes[2],
                2 * tri_nodes[2] + 1,
            ],
            dtype=int,
        )
        for a, ia in enumerate(dofs):
            for b, ib in enumerate(dofs):
                full[ia, ib] += ke[a, b]

    external = np.arange(2 * n, dtype=int)
    internal = np.array([2 * center, 2 * center + 1], dtype=int)
    Kaa = full[np.ix_(external, external)]
    Kai = full[np.ix_(external, internal)]
    Kia = full[np.ix_(internal, external)]
    Kii = full[np.ix_(internal, internal)]
    condensed = Kaa - Kai @ np.linalg.solve(Kii, Kia)
    if np.all(order == np.arange(n)):
        return condensed

    result = np.zeros_like(condensed)
    dof_order = np.empty(2 * n, dtype=int)
    dof_order[0::2] = 2 * order
    dof_order[1::2] = 2 * order + 1
    result[np.ix_(dof_order, dof_order)] = condensed
    return result


def polygon_cut_cell_sample_strains(
    coords: np.ndarray,
    element_u: np.ndarray,
) -> np.ndarray:
    """Return CST subtriangle strains after interpolating the condensed centroid."""

    xy = orient_counterclockwise(coords)
    n = len(xy)
    centroid = polygon_centroid(xy)
    local = np.vstack([xy, centroid])
    u_external = np.asarray(element_u, dtype=float).reshape(2 * n)
    center_u = np.mean(u_external.reshape(n, 2), axis=0)
    u_local = np.concatenate([u_external, center_u])
    strains = []
    center = n
    for i in range(n):
        tri_nodes = (i, (i + 1) % n, center)
        tri_coords = local[list(tri_nodes)]
        B, area = cst_B_matrix(tri_coords)
        if abs(area) <= 1.0e-14:
            continue
        dofs = np.array(
            [
                2 * tri_nodes[0],
                2 * tri_nodes[0] + 1,
                2 * tri_nodes[1],
                2 * tri_nodes[1] + 1,
                2 * tri_nodes[2],
                2 * tri_nodes[2] + 1,
            ],
            dtype=int,
        )
        strains.append(B @ u_local[dofs])
    return np.asarray(strains, dtype=float)
