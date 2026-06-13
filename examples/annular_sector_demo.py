from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    PlaneStressMaterial,
    annular_sector_mesh,
    assemble_stiffness,
    element_results,
    solve_dirichlet,
)


def prescribe_radial_displacement(
    prescribed: dict[int, float],
    nodes: np.ndarray,
    node_ids: np.ndarray,
    center: np.ndarray,
    value: float,
) -> None:
    for node_id in node_ids:
        i = int(node_id)
        radial = nodes[i] - center
        radial /= np.linalg.norm(radial)
        prescribed[2 * i] = value * radial[0]
        prescribed[2 * i + 1] = value * radial[1]


def main() -> None:
    center = np.array([0.0, 0.0])
    mesh = annular_sector_mesh(
        inner_radius=0.4,
        outer_radius=1.0,
        radial_divisions=5,
        angular_divisions=24,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
        center=(float(center[0]), float(center[1])),
    )
    material = PlaneStressMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    thickness = 0.01

    K = assemble_stiffness(mesh, material.D, thickness)
    loads = np.zeros(2 * len(mesh.nodes), dtype=float)

    prescribed: dict[int, float] = {}
    prescribe_radial_displacement(
        prescribed,
        mesh.nodes,
        mesh.node_sets["inner"],
        center,
        value=0.0,
    )
    prescribe_radial_displacement(
        prescribed,
        mesh.nodes,
        mesh.node_sets["outer"],
        center,
        value=1.0e-3,
    )

    result = solve_dirichlet(K, loads, prescribed)
    uv = result.displacement.reshape((-1, 2))
    values = element_results(mesh, result.displacement, material.D)

    reaction_norm = np.linalg.norm(result.reactions[result.fixed_dofs])
    print(f"nodes: {len(mesh.nodes)}, elements: {len(mesh.elements)}")
    print(f"max displacement: {np.linalg.norm(uv, axis=1).max():.3e} m")
    print(f"reaction norm on fixed/prescribed dofs: {reaction_norm:.3e} N")

    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "annular_sector_demo.png"

    scale = 80.0
    deformed = mesh.nodes + scale * uv
    polygons = [deformed[conn] for conn in mesh.elements]

    fig, ax = plt.subplots(figsize=(7.0, 6.2), constrained_layout=True)
    collection = PolyCollection(
        polygons,
        array=values["von_mises"],
        cmap="viridis",
        edgecolors=(0.0, 0.0, 0.0, 0.25),
        linewidths=0.35,
    )
    ax.add_collection(collection)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Annular sector element demo, deformed shape x{scale:g}")
    fig.colorbar(collection, ax=ax, label="von Mises stress [Pa]")
    fig.savefig(out_path, dpi=180)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
