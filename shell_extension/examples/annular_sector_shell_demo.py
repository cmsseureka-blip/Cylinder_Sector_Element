from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from plate_element import solve_dirichlet  # noqa: E402
from shell_extension import (  # noqa: E402
    MindlinShellMaterial,
    annular_sector_trig_shell_mesh,
    assemble_shell_stiffness,
    shell_element_results,
    transverse_pressure_load,
)


def main() -> None:
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=1.0,
        outer_radius=2.0,
        radial_divisions=3,
        angular_divisions=8,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    material = MindlinShellMaterial(
        young_modulus=210.0e9,
        poisson_ratio=0.3,
        thickness=0.04,
    )
    K = assemble_shell_stiffness(mesh, material)
    loads = transverse_pressure_load(mesh, pressure=2.0e4)

    prescribed: dict[int, float] = {}
    for node_id in mesh.node_sets["inner"]:
        base = mesh.dofs_per_node * int(node_id)
        for offset in range(mesh.dofs_per_node):
            prescribed[base + offset] = 0.0

    result = solve_dirichlet(K, loads, prescribed)
    w = result.displacement[2:: mesh.dofs_per_node]
    print(f"nodes: {len(mesh.nodes)}")
    print(f"elements: {len(mesh.elements)}")
    print(f"max w: {np.max(w):.6e}")

    results = shell_element_results(mesh, result.displacement, material)
    print(f"max |Mx,My,Mxy|: {np.max(np.abs(results['bending_moment'])):.6e}")

    save_deformed_plot(mesh, result.displacement, ROOT / "output" / "annular_sector_shell_demo.png")


def save_deformed_plot(mesh, displacement: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dof = mesh.dofs_per_node
    w = displacement[2::dof]
    scale = 0.2 / max(float(np.max(np.abs(w))), 1.0e-16)

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    for conn in mesh.elements:
        xy = mesh.nodes[conn]
        zz = scale * w[conn]
        order = [0, 2, 4, 5, 3, 1, 0]
        ax.plot(xy[order, 0], xy[order, 1], zz[order], color="#1f77b4", linewidth=1.0)
    ax.set_title("Trig annular sector shell, deformed w")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("scaled w")
    ax.set_box_aspect((1.0, 1.0, 0.35))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
