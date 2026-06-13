from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorSolidGeometry,
    SolidMaterial,
    annular_sector_solid_mesh,
    annular_sector_solid_volume,
    assemble_stiffness,
    element_results,
    h8_annular_sector_solid_mesh,
    h8_volume,
    solve_dirichlet,
)


def main() -> None:
    cases = [
        ("coarse", 1, 6, 1),
        ("medium", 2, 12, 2),
        ("fine", 4, 24, 3),
    ]
    params = dict(
        inner_radius=0.45,
        outer_radius=1.0,
        height=0.35,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    rows = []
    for label, radial_divisions, angular_divisions, axial_divisions in cases:
        curved = annular_sector_solid_mesh(
            **params,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            axial_divisions=axial_divisions,
        )
        straight = h8_annular_sector_solid_mesh(
            **params,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            axial_divisions=axial_divisions,
        )
        exact_volume = sum_curved_volume(curved)
        h8_volume_value = sum_h8_volume(straight)
        curved_result = solve_case(curved, material)
        h8_result = solve_case(straight, material)
        rows.append(
            {
                "label": label,
                "elements": len(curved.elements),
                "h8_volume_error": abs(h8_volume_value - exact_volume) / exact_volume,
                "curved_reaction": curved_result["reaction_norm"],
                "h8_reaction": h8_result["reaction_norm"],
                "curved_vm": curved_result["max_vm"],
                "h8_vm": h8_result["max_vm"],
            }
        )

    print_table(rows)
    save_plot(rows)


def solve_case(mesh, material: SolidMaterial) -> dict[str, float]:
    K = assemble_stiffness(mesh, material.D)
    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    prescribed = {}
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
    values = element_results(mesh, result.displacement, material.D)
    return {
        "reaction_norm": float(np.linalg.norm(result.reactions[result.fixed_dofs])),
        "max_vm": float(values["von_mises"].max()),
    }


def sum_curved_volume(mesh) -> float:
    center = np.asarray(mesh.metadata["center"], dtype=float)
    total = 0.0
    for conn in mesh.elements:
        geometry = AnnularSectorSolidGeometry.from_nodes(center, mesh.nodes[conn])
        total += annular_sector_solid_volume(geometry)
    return float(total)


def sum_h8_volume(mesh) -> float:
    return float(sum(h8_volume(mesh.nodes[conn]) for conn in mesh.elements))


def print_table(rows: list[dict[str, float]]) -> None:
    print("H8 vs curved annular sector solid, same cylindrical nodes")
    print(
        "case     elems  H8 volume err  reaction curved/H8 [N]     max VM curved/H8 [Pa]"
    )
    for row in rows:
        print(
            f"{row['label']:<8} {row['elements']:>5d}  "
            f"{row['h8_volume_error']:>12.3e}   "
            f"{row['curved_reaction']:>10.3e} / {row['h8_reaction']:>10.3e}   "
            f"{row['curved_vm']:>10.3e} / {row['h8_vm']:>10.3e}"
        )


def save_plot(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "compare_h8_solid_sector.png"

    labels = [row["label"] for row in rows]
    x = np.arange(len(labels))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), constrained_layout=True)
    axes[0].bar(x, [row["h8_volume_error"] for row in rows], color="#6366f1")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, labels)
    axes[0].set_title("H8 geometry volume error")
    axes[0].set_ylabel("relative error")

    axes[1].bar(
        x - width / 2,
        [row["curved_reaction"] for row in rows],
        width,
        label="curved",
        color="#10b981",
    )
    axes[1].bar(
        x + width / 2,
        [row["h8_reaction"] for row in rows],
        width,
        label="H8",
        color="#f97316",
    )
    axes[1].set_xticks(x, labels)
    axes[1].set_title("reaction norm")
    axes[1].set_ylabel("N")
    axes[1].legend()
    fig.savefig(out_path, dpi=180)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
