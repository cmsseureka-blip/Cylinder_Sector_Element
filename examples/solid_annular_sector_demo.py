from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    SolidMaterial,
    annular_sector_solid_mesh,
    assemble_stiffness,
    element_results,
    solve_dirichlet,
)


def main() -> None:
    mesh = annular_sector_solid_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        height=0.35,
        radial_divisions=3,
        angular_divisions=14,
        axial_divisions=3,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    K = assemble_stiffness(mesh, material.D)
    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)

    prescribed: dict[int, float] = {}
    for node_id in mesh.node_sets["inner"]:
        i = int(node_id)
        prescribed[3 * i] = 0.0
        prescribed[3 * i + 1] = 0.0
        prescribed[3 * i + 2] = 0.0
    for node_id in mesh.node_sets["outer"]:
        i = int(node_id)
        radial = mesh.nodes[i, :2] / np.linalg.norm(mesh.nodes[i, :2])
        prescribed[3 * i] = 7.5e-4 * radial[0]
        prescribed[3 * i + 1] = 7.5e-4 * radial[1]

    result = solve_dirichlet(K, loads, prescribed)
    uvw = result.displacement.reshape((-1, 3))
    values = element_results(mesh, result.displacement, material.D)

    print(f"nodes: {len(mesh.nodes)}, elements: {len(mesh.elements)}")
    print(f"max displacement: {np.linalg.norm(uvw, axis=1).max():.3e} m")
    print(f"max von Mises stress: {values['von_mises'].max():.3e} Pa")

    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "solid_annular_sector_demo.png"

    scale = 80.0
    deformed = mesh.nodes + scale * uvw
    faces, colors = boundary_faces(mesh, deformed, values["von_mises"])

    fig = plt.figure(figsize=(8.0, 6.5), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    collection = Poly3DCollection(faces, linewidths=0.25, edgecolors=(0, 0, 0, 0.25))
    collection.set_array(np.asarray(colors))
    collection.set_cmap("viridis")
    ax.add_collection3d(collection)
    collection.set_clim(float(np.min(colors)), float(np.max(colors)))

    mins = deformed.min(axis=0)
    maxs = deformed.max(axis=0)
    set_equal_3d_limits(ax, mins, maxs)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(f"Solid annular sector demo, deformed shape x{scale:g}")
    fig.colorbar(collection, ax=ax, shrink=0.72, label="von Mises stress [Pa]")
    fig.savefig(out_path, dpi=180)
    print(f"saved: {out_path}")


def boundary_faces(mesh, deformed: np.ndarray, element_values: np.ndarray):
    face_indices = {
        "inner": [0, 3, 7, 4],
        "outer": [1, 2, 6, 5],
        "bottom": [0, 1, 2, 3],
        "top": [4, 5, 6, 7],
        "start": [0, 1, 5, 4],
        "end": [3, 2, 6, 7],
    }
    center = np.asarray(mesh.metadata["center"], dtype=float)
    inner_radius = mesh.metadata["inner_radius"]
    outer_radius = mesh.metadata["outer_radius"]
    z_bottom = mesh.metadata["z_bottom"]
    z_top = mesh.metadata["z_top"]
    theta_start = mesh.metadata["theta_start"]
    theta_end = mesh.metadata["theta_end"]
    tol = 1e-8

    faces = []
    colors = []
    for conn, value in zip(mesh.elements, element_values):
        original = mesh.nodes[conn]
        for name, local_ids in face_indices.items():
            face = original[local_ids]
            if _is_boundary_face(
                name,
                face,
                center,
                inner_radius,
                outer_radius,
                z_bottom,
                z_top,
                theta_start,
                theta_end,
                tol,
            ):
                faces.append(deformed[conn[local_ids]])
                colors.append(float(value))
    return faces, colors


def _is_boundary_face(
    name: str,
    face: np.ndarray,
    center: np.ndarray,
    inner_radius: float,
    outer_radius: float,
    z_bottom: float,
    z_top: float,
    theta_start: float,
    theta_end: float,
    tol: float,
) -> bool:
    if name == "inner":
        radii = np.linalg.norm(face[:, :2] - center, axis=1)
        return np.max(np.abs(radii - inner_radius)) < tol
    if name == "outer":
        radii = np.linalg.norm(face[:, :2] - center, axis=1)
        return np.max(np.abs(radii - outer_radius)) < tol
    if name == "bottom":
        return np.max(np.abs(face[:, 2] - z_bottom)) < tol
    if name == "top":
        return np.max(np.abs(face[:, 2] - z_top)) < tol
    angles = np.arctan2(face[:, 1] - center[1], face[:, 0] - center[0])
    target = theta_start if name == "start" else theta_end
    diffs = (angles - target + np.pi) % (2.0 * np.pi) - np.pi
    return np.max(np.abs(diffs)) < tol


def set_equal_3d_limits(ax, mins: np.ndarray, maxs: np.ndarray) -> None:
    center = 0.5 * (mins + maxs)
    radius = 0.5 * np.max(maxs - mins)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


if __name__ == "__main__":
    main()
