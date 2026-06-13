from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorGeometry,
    PlaneStressMaterial,
    annular_sector_area,
    annular_sector_mesh,
    assemble_stiffness,
    element_results,
    q4_annular_sector_mesh,
    solve_dirichlet,
)
from plate_element.elements import q4_B_matrix  # noqa: E402


def main() -> None:
    cases = [
        ("coarse", 2, 6),
        ("medium", 4, 12),
        ("fine", 8, 24),
    ]
    params = dict(
        inner_radius=0.45,
        outer_radius=1.0,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    material = PlaneStressMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    rows = []
    for label, radial_divisions, angular_divisions in cases:
        curved = annular_sector_mesh(
            **params,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
        )
        straight = q4_annular_sector_mesh(
            **params,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
        )
        exact_area = sum_curved_area(curved)
        curved_result = solve_case(curved, material)
        q4_result = solve_case(straight, material)
        q4_area = sum_q4_area(straight)
        rows.append(
            {
                "label": label,
                "elements": len(curved.elements),
                "q4_area_error": abs(q4_area - exact_area) / exact_area,
                "curved_reaction": curved_result["reaction_norm"],
                "q4_reaction": q4_result["reaction_norm"],
                "curved_vm": curved_result["max_vm"],
                "q4_vm": q4_result["max_vm"],
            }
        )

    write_outputs(rows)
    print_table(rows)
    save_plot(rows)


def solve_case(mesh, material: PlaneStressMaterial) -> dict[str, float]:
    K = assemble_stiffness(mesh, material.D, thickness=0.01)
    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    prescribed = {}
    for node_id in mesh.node_sets["inner"]:
        i = int(node_id)
        prescribed[2 * i] = 0.0
        prescribed[2 * i + 1] = 0.0
    for node_id in mesh.node_sets["outer"]:
        i = int(node_id)
        radial = mesh.nodes[i] / np.linalg.norm(mesh.nodes[i])
        prescribed[2 * i] = 1.0e-3 * radial[0]
        prescribed[2 * i + 1] = 1.0e-3 * radial[1]

    result = solve_dirichlet(K, loads, prescribed)
    values = element_results(mesh, result.displacement, material.D)
    return {
        "reaction_norm": float(np.linalg.norm(result.reactions[result.fixed_dofs])),
        "max_vm": float(values["von_mises"].max()),
    }


def sum_curved_area(mesh) -> float:
    center = np.asarray(mesh.metadata["center"], dtype=float)
    total = 0.0
    for conn in mesh.elements:
        geometry = AnnularSectorGeometry.from_nodes(center, *mesh.nodes[conn])
        total += annular_sector_area(geometry)
    return float(total)


def sum_q4_area(mesh) -> float:
    points, weights = leggauss(2)
    total = 0.0
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        for xi, wx in zip(points, weights):
            for eta, wy in zip(points, weights):
                _, detJ = q4_B_matrix(coords, float(xi), float(eta))
                total += wx * wy * detJ
    return float(total)


def print_table(rows: list[dict[str, float]]) -> None:
    print("Q4 vs curved annular sector, same polar nodes")
    print(
        "case     elems  Q4 area err   reaction curved/Q4 [N]      max VM curved/Q4 [Pa]"
    )
    for row in rows:
        print(
            f"{row['label']:<8} {row['elements']:>5d}  "
            f"{row['q4_area_error']:>11.3e}   "
            f"{row['curved_reaction']:>10.3e} / {row['q4_reaction']:>10.3e}   "
            f"{row['curved_vm']:>10.3e} / {row['q4_vm']:>10.3e}"
        )


def write_outputs(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)

    csv_path = out_dir / "plate2d_q4_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {csv_path}")

    tex_path = out_dir / "plate2d_q4_comparison_table.tex"
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"Case & Elements & Q4 area error & Reaction ratio & Max $\sigma_{vm}$ ratio \\",
        r"\hline",
    ]
    for row in rows:
        reaction_ratio = row["q4_reaction"] / row["curved_reaction"]
        vm_ratio = row["q4_vm"] / row["curved_vm"]
        lines.append(
            f"{row['label']} & "
            f"{row['elements']:d} & "
            f"{row['q4_area_error']:.3e} & "
            f"{reaction_ratio:.4f} & "
            f"{vm_ratio:.4f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {tex_path}")


def save_plot(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "compare_q4_annular_sector.png"

    labels = [row["label"] for row in rows]
    x = np.arange(len(labels))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), constrained_layout=True)
    axes[0].bar(x, [row["q4_area_error"] for row in rows], color="#3b82f6")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, labels)
    axes[0].set_title("Q4 geometry area error")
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
        [row["q4_reaction"] for row in rows],
        width,
        label="Q4",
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
