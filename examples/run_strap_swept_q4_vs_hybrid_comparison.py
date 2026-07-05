from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from draw_strap_swept_q4_vs_hybrid_mesh import build_swept_q4_mesh  # noqa: E402
from plate_element.material import PlaneStressMaterial  # noqa: E402
from run_reference_strap_plate_comparison import Element, Mesh, solve_strap_case  # noqa: E402
from run_strap_uniform_q4_cutcell_study import MODES, build_uniform_q4_cutcell_strap  # noqa: E402
from strap_input import DEFAULT_INPUT, load_strap_input  # noqa: E402

OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"


def main() -> None:
    args = parse_args()
    config = load_strap_input(args.input)
    levels = config.solve_levels
    reference_level = levels[-1].label
    OUT.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.30)
    rows: list[dict[str, float | int | str]] = []
    for item in levels:
        level, n, target_h = item.label, item.n, item.target_h
        swept = swept_q4_to_solver_mesh(build_swept_q4_mesh(n, target_h=target_h), n, target_h)
        hybrid = build_uniform_q4_cutcell_strap(n, mode=MODES[1], target_h=target_h)
        for label, mesh in (("swept_q4", swept), ("hybrid_as6_c5", hybrid)):
            result = solve_strap_case(mesh, material)
            row = {
                "mesh": label,
                "level": level,
                "N": n,
                "target_h": target_h,
                "nodes": int(result["nodes"]),
                "dofs": int(result["dofs"]),
                "q4_elements": int(result["q4_elements"]),
                "c5_elements": int(result["cut_cell5_elements"]),
                "as6_elements": int(result["annular_sector6_elements"]),
                "strain_energy": float(result["strain_energy"]),
                "loaded_hole_mean_uy": loaded_hole_mean_uy(mesh, np.asarray(result["displacement"], dtype=float)),
                "reaction": float(result["total_vertical_reaction"]),
            }
            rows.append(row)
            print(row)
    add_reference_errors(rows, reference_level=reference_level)
    write_csv(rows, OUT / "strap_swept_q4_vs_hybrid_results.csv")
    draw_convergence(rows, OUT / "strap_swept_q4_vs_hybrid_convergence", reference_level=reference_level)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solve swept-Q4 versus AS6/C5 strap comparison.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to a key-value text input file.",
    )
    return parser.parse_args()


def swept_q4_to_solver_mesh(visual_mesh, n: int, target_h: float) -> Mesh:
    nodes = visual_mesh.node_array
    elements = tuple(Element("Q4", tuple(int(node) for node in conn)) for conn in visual_mesh.elements)
    centers = {
        "lower_fixed": np.array([0.03, 0.03], dtype=float),
        "upper_fixed": np.array([0.03, 0.20], dtype=float),
        "right_loaded": np.array([0.20, 0.03], dtype=float),
    }
    hole_radius = 0.0125
    hole_nodes = {
        label: collect_circle_nodes(nodes, center, hole_radius)
        for label, center in centers.items()
    }
    return Mesh(
        nodes=nodes,
        elements=elements,
        hole_nodes=hole_nodes,
        metadata={
            "mode": "swept_q4",
            "N": n,
            "hole_radius": hole_radius,
            "arm_half_width": 0.03,
            "inner_fillet_radius": 0.0,
            "q4_target_h": target_h,
            "vertical_q4_columns": 0,
            "horizontal_q4_rows": 0,
            "q": 10.0,
            "thickness": 0.01,
        },
    )


def collect_circle_nodes(nodes: np.ndarray, center: np.ndarray, radius: float) -> tuple[int, ...]:
    distances = np.linalg.norm(nodes - center, axis=1)
    ids = np.where(np.abs(distances - radius) <= 1.0e-7)[0]
    if len(ids) < 8:
        raise ValueError(f"not enough circle nodes found around {center}: {len(ids)}")
    angles = np.unwrap(np.arctan2(nodes[ids, 1] - center[1], nodes[ids, 0] - center[0]))
    return tuple(int(ids[index]) for index in np.argsort(angles))


def add_reference_errors(rows: list[dict[str, float | int | str]], *, reference_level: str) -> None:
    reference = next(row for row in rows if row["mesh"] == "hybrid_as6_c5" and row["level"] == reference_level)
    ref_energy = float(reference["strain_energy"])
    ref_uy = float(reference["loaded_hole_mean_uy"])
    for row in rows:
        row["err_energy_ref"] = abs(float(row["strain_energy"]) - ref_energy) / abs(ref_energy)
        row["err_loaded_hole_uy_ref"] = abs(float(row["loaded_hole_mean_uy"]) - ref_uy) / abs(ref_uy)


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def loaded_hole_mean_uy(mesh: Mesh, displacement: np.ndarray) -> float:
    nodes = np.asarray(mesh.hole_nodes["right_loaded"], dtype=int)
    return float(np.mean(displacement[2 * nodes + 1]))


def draw_convergence(rows: list[dict[str, float | int | str]], stem: Path, *, reference_level: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), constrained_layout=True)
    metrics = (
        ("err_energy_ref", r"$e_U$"),
        ("err_loaded_hole_uy_ref", r"$e_{\bar{u}_y,\ loaded\ hole}$"),
    )
    styles = {
        "swept_q4": ("o", "#2563eb", "swept only-Q4"),
        "hybrid_as6_c5": ("s", "#c2410c", "Q4 + AS6/C5"),
    }
    for ax, (metric, ylabel) in zip(axes, metrics):
        for mesh_key, (marker, color, label) in styles.items():
            selected = [row for row in rows if row["mesh"] == mesh_key and row["level"] != reference_level]
            x = np.asarray([float(row["dofs"]) for row in selected])
            y = np.asarray([float(row[metric]) for row in selected])
            ax.loglog(x, y, marker=marker, color=color, label=label)
        ax.set_xlabel("DOF")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", color="#d7d7d7", linewidth=0.45)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
