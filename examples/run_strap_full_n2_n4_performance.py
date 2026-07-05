from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from check_exported_node_connectivity_input import MeshBlock, parse_deck  # noqa: E402
from plate_element.material import PlaneStressMaterial  # noqa: E402
from run_reference_strap_plate_comparison import Element, Mesh, solve_strap_case  # noqa: E402

OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"
INPUTS = ROOT / "inputs"
PYTHON = sys.executable
EVAL_LEVELS = (2, 4, 8)
REFERENCE_N = 16
OUTPUT_STEM = "strap_full_n2_n4_n8_refn16_performance"

RI = 0.0125
ARM_HALF_WIDTH = 0.03
LOWER = np.asarray([0.03, 0.03], dtype=float)
UPPER = np.asarray([0.03, 0.20], dtype=float)
RIGHT = np.asarray([0.20, 0.03], dtype=float)
CENTERS = {
    "lower_fixed": LOWER,
    "upper_fixed": UPPER,
    "right_loaded": RIGHT,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_inputs()
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.30)
    rows = []
    for n in EVAL_LEVELS:
        blocks = parse_deck(INPUTS / f"strap_full_n{n}_node_connectivity_input.txt")
        for block in blocks:
            mesh = block_to_solver_mesh(block, n)
            start = time.perf_counter()
            result = solve_strap_case(mesh, material)
            elapsed = time.perf_counter() - start
            row = make_row(block, mesh, result, elapsed)
            rows.append(row)
            print({key: value for key, value in row.items() if key not in {"displacement"}})
    reference_row = solve_reference(material)
    print({key: value for key, value in reference_row.items() if key not in {"displacement"}})
    add_reference_errors(rows, reference_row)
    all_rows = rows + [reference_row]
    write_csv(all_rows, OUT / f"{OUTPUT_STEM}.csv")
    write_latex(all_rows, OUT / f"{OUTPUT_STEM}_table.tex")
    draw_performance(rows, reference_row, OUT / OUTPUT_STEM)


def ensure_inputs() -> None:
    required = (*EVAL_LEVELS, REFERENCE_N)
    missing = [INPUTS / f"strap_full_n{n}_node_connectivity_input.txt" for n in required if not (INPUTS / f"strap_full_n{n}_node_connectivity_input.txt").exists()]
    if not missing:
        return
    subprocess.run(
        [
            PYTHON,
            str(ROOT / "examples" / "export_strap_full_n2_model.py"),
            "--N",
            *(str(n) for n in required),
            "--check",
        ],
        cwd=str(ROOT),
        check=True,
    )


def solve_reference(material: PlaneStressMaterial) -> dict[str, float | int | str]:
    blocks = parse_deck(INPUTS / f"strap_full_n{REFERENCE_N}_node_connectivity_input.txt")
    reference_block = next(block for block in blocks if "hybrid" in block.name)
    mesh = block_to_solver_mesh(reference_block, REFERENCE_N)
    start = time.perf_counter()
    result = solve_strap_case(mesh, material)
    elapsed = time.perf_counter() - start
    row = make_row(reference_block, mesh, result, elapsed)
    row["is_reference"] = 1
    row["err_energy_ref"] = 0.0
    row["err_loaded_hole_uy_ref"] = 0.0
    row["err_loaded_hole_vm_ref"] = 0.0
    return row


def block_to_solver_mesh(block: MeshBlock, n: int) -> Mesh:
    node_ids = sorted(block.nodes)
    if node_ids != list(range(1, len(node_ids) + 1)):
        raise ValueError(f"{block.name}: expected contiguous 1-based node ids")
    nodes = np.asarray([block.nodes[node_id] for node_id in node_ids], dtype=float)
    elements = tuple(solver_element(kind, conn, nodes) for _, kind, conn in block.elements)
    exact = "hybrid" in block.name
    mode = "hybrid" if exact else "swept_q4"
    return Mesh(
        nodes=nodes,
        elements=elements,
        hole_nodes=collect_hole_nodes(nodes),
        metadata={
            "mode": mode,
            "N": n,
            "hole_radius": RI,
            "arm_half_width": ARM_HALF_WIDTH,
            "inner_fillet_radius": 0.0,
            "q4_target_h": 0.03 / n,
            "vertical_q4_columns": 0,
            "horizontal_q4_rows": 0,
            "q": 10.0,
            "thickness": 0.01,
        },
    )


def solver_element(kind: str, conn: tuple[int, ...], nodes: np.ndarray) -> Element:
    zero_based = tuple(node - 1 for node in conn)
    if kind == "AS6":
        return Element(kind, zero_based, center=tuple(infer_as6_center(nodes[list(zero_based)])))
    return Element(kind, zero_based)


def infer_as6_center(coords: np.ndarray) -> np.ndarray:
    candidates = [UPPER, RIGHT]
    inner = coords[[0, 2, 4]]
    outer = coords[[1, 3, 5]]
    best = min(
        candidates,
        key=lambda center: float(
            np.mean(np.abs(np.linalg.norm(inner - center, axis=1) - RI))
            + np.mean(np.abs(np.linalg.norm(outer - center, axis=1) - 0.5 * ARM_HALF_WIDTH))
        ),
    )
    return np.asarray(best, dtype=float)


def collect_hole_nodes(nodes: np.ndarray) -> dict[str, tuple[int, ...]]:
    result = {}
    for label, center in CENTERS.items():
        distances = np.linalg.norm(nodes - center, axis=1)
        ids = np.where(np.abs(distances - RI) <= 1.0e-8)[0]
        if len(ids) < 4:
            raise ValueError(f"{label}: expected at least 4 hole nodes, got {len(ids)}")
        angles = np.unwrap(np.arctan2(nodes[ids, 1] - center[1], nodes[ids, 0] - center[0]))
        result[label] = tuple(int(ids[index]) for index in np.argsort(angles))
    return result


def make_row(block: MeshBlock, mesh: Mesh, result: dict[str, object], elapsed: float) -> dict[str, float | int | str]:
    displacement = np.asarray(result["displacement"], dtype=float)
    loaded = np.asarray(mesh.hole_nodes["right_loaded"], dtype=int)
    mean_uy = float(np.mean(displacement[2 * loaded + 1]))
    q4_count = sum(1 for element in mesh.elements if element.kind == "Q4")
    c5_count = sum(1 for element in mesh.elements if element.kind == "C5")
    as6_count = sum(1 for element in mesh.elements if element.kind == "AS6")
    return {
        "mesh": str(mesh.metadata["mode"]),
        "label": "Q4 + C5/AS6" if str(mesh.metadata["mode"]) == "hybrid" else "swept Q4",
        "N": int(mesh.metadata["N"]),
        "nodes": len(mesh.nodes),
        "dofs": 2 * len(mesh.nodes),
        "elements": len(mesh.elements),
        "q4_elements": q4_count,
        "c5_elements": c5_count,
        "as6_elements": as6_count,
        "solve_time_s": elapsed,
        "strain_energy": float(result["strain_energy"]),
        "loaded_hole_mean_uy": mean_uy,
        "reaction": float(result["total_vertical_reaction"]),
        "reference_load": float(result["total_reference_load"]),
        "reaction_error": abs(float(result["total_vertical_reaction"]) - float(result["total_reference_load"])) / abs(float(result["total_reference_load"])),
        "hole_boundary_error": float(result["hole_boundary_error"]),
        "hole_area_error": float(result["hole_area_error"]),
        "max_von_mises": float(result["max_von_mises"]),
        "max_loaded_hole_von_mises": float(result["max_loaded_hole_von_mises"]),
        "is_reference": 0,
    }


def add_reference_errors(rows: list[dict[str, float | int | str]], reference: dict[str, float | int | str]) -> None:
    ref_energy = float(reference["strain_energy"])
    ref_uy = float(reference["loaded_hole_mean_uy"])
    ref_vm = float(reference["max_loaded_hole_von_mises"])
    for row in rows:
        row["err_energy_ref"] = abs(float(row["strain_energy"]) - ref_energy) / abs(ref_energy)
        row["err_loaded_hole_uy_ref"] = abs(float(row["loaded_hole_mean_uy"]) - ref_uy) / abs(ref_uy)
        row["err_loaded_hole_vm_ref"] = abs(float(row["max_loaded_hole_von_mises"]) - ref_vm) / abs(ref_vm)


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{llrrrrrrrr}",
        r"\hline",
        r"Mesh & $N$ & DOF & Q4 & C5 & AS6 & $U$ & $e_U$ & $\bar{u}_y$ & $e_{\bar{u}}$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['label']} & {int(row['N'])} & {int(row['dofs'])} & "
            f"{int(row['q4_elements'])} & {int(row['c5_elements'])} & {int(row['as6_elements'])} & "
            f"{float(row['strain_energy']):.3e} & {float(row['err_energy_ref']):.3e} & "
            f"{float(row['loaded_hole_mean_uy']):.3e} & {float(row['err_loaded_hole_uy_ref']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def draw_performance(
    rows: list[dict[str, float | int | str]],
    reference: dict[str, float | int | str],
    stem: Path,
) -> None:
    styles = {
        "swept_q4": {"label": "swept Q4", "color": "#2563eb", "marker": "o"},
        "hybrid": {"label": "Q4 + C5/AS6", "color": "#c2410c", "marker": "s"},
    }
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), constrained_layout=True)
    for mesh_key, style in styles.items():
        selected = sorted([row for row in rows if row["mesh"] == mesh_key], key=lambda row: int(row["N"]))
        dof = np.asarray([float(row["dofs"]) for row in selected])
        energy_error = np.asarray([max(float(row["err_energy_ref"]), 1.0e-16) for row in selected])
        displacement_error = np.asarray([max(float(row["err_loaded_hole_uy_ref"]), 1.0e-16) for row in selected])
        solve_time = np.asarray([float(row["solve_time_s"]) for row in selected])
        axes[0].loglog(dof, energy_error, marker=style["marker"], color=style["color"], label=style["label"])
        axes[1].loglog(dof, displacement_error, marker=style["marker"], color=style["color"], label=style["label"])
        axes[2].plot(dof, solve_time, marker=style["marker"], color=style["color"], label=style["label"])
    axes[2].scatter(
        [float(reference["dofs"])],
        [float(reference["solve_time_s"])],
        marker="*",
        s=110,
        color="#111827",
        label=f"N={REFERENCE_N} hybrid reference",
        zorder=4,
    )
    axes[0].set_ylabel("relative strain-energy error")
    axes[1].set_ylabel("relative loaded-hole displacement error")
    axes[2].set_ylabel("wall time (s)")
    for ax in axes:
        ax.set_xlabel("DOF")
        ax.grid(True, which="both", color="#d8d8d8", linewidth=0.5)
    for ax in axes[:2]:
        ax.set_xticks([100, 300, 1000])
        ax.set_xticklabels(["100", "300", "1000"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", labelsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
