from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    PlaneStressMaterial,
    assemble_stiffness,
    disc_tri_mesh,
    element_results,
    solve_dirichlet,
)


def analytic_displacement(nodes: np.ndarray, eps0: float, poisson_ratio: float) -> np.ndarray:
    uv = np.zeros_like(nodes)
    uv[:, 0] = eps0 * nodes[:, 0]
    uv[:, 1] = -poisson_ratio * eps0 * nodes[:, 1]
    return uv


def main() -> None:
    radius = 1.0
    thickness = 0.01
    eps0 = 1.0e-3
    material = PlaneStressMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    mesh = disc_tri_mesh(
        radius=radius,
        radial_divisions=10,
        angular_divisions=64,
    )
    K = assemble_stiffness(mesh, material.D, thickness)
    loads = np.zeros(2 * len(mesh.nodes), dtype=float)

    exact_uv = analytic_displacement(mesh.nodes, eps0, material.poisson_ratio)
    prescribed = {}
    for node_id in mesh.node_sets["outer"]:
        prescribed[2 * int(node_id)] = exact_uv[node_id, 0]
        prescribed[2 * int(node_id) + 1] = exact_uv[node_id, 1]

    result = solve_dirichlet(K, loads, prescribed)
    uv = result.displacement.reshape((-1, 2))
    values = element_results(mesh, result.displacement, material.D)

    max_error = float(np.max(np.linalg.norm(uv - exact_uv, axis=1)))
    mean_stress = values["stress"].mean(axis=0)
    expected_sigma_x = material.young_modulus * eps0
    print(f"nodes: {len(mesh.nodes)}, elements: {len(mesh.elements)}")
    print(f"max displacement error vs analytic linear field: {max_error:.3e} m")
    print(
        "mean stress [sigma_x, sigma_y, tau_xy]: "
        f"[{mean_stress[0]:.3e}, {mean_stress[1]:.3e}, {mean_stress[2]:.3e}] Pa"
    )
    print(f"expected sigma_x: {expected_sigma_x:.3e} Pa")

    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "disk_uniaxial.png"

    scale = 80.0
    deformed = mesh.nodes + scale * uv
    tri = Triangulation(deformed[:, 0], deformed[:, 1], mesh.elements)

    fig, ax = plt.subplots(figsize=(7.0, 6.0), constrained_layout=True)
    artist = ax.tripcolor(
        tri,
        facecolors=values["von_mises"],
        shading="flat",
        cmap="viridis",
        vmin=0.0,
        vmax=expected_sigma_x,
    )
    ax.triplot(tri, color="black", linewidth=0.25, alpha=0.25)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Plane stress disk, deformed shape x{scale:g}")
    fig.colorbar(artist, ax=ax, label="von Mises stress [Pa]")
    fig.savefig(out_path, dpi=180)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
