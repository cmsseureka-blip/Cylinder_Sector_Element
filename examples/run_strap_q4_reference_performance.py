from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from export_strap_full_n2_model import A, LOWER, RI, RIGHT, UPPER, MeshBuilder, build_full_strap  # noqa: E402
from plate_element.material import PlaneStressMaterial  # noqa: E402
from run_reference_strap_plate_comparison import Element, Mesh, solve_strap_case  # noqa: E402

OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"
INPUTS = ROOT / "inputs"
EVAL_LEVELS = (2, 4, 8)
REFERENCE_N = 256

CENTERS = {
    "lower_fixed": LOWER,
    "upper_fixed": UPPER,
    "right_loaded": RIGHT,
}


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    INPUTS.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.30)

    rows = []
    for n in args.eval_levels:
        for mode in ("swept", "hybrid"):
            mesh_builder = build_full_strap(mode, n)
            row = solve_builder(mesh_builder, mode, n, material)
            rows.append(row)
            print(compact(row), flush=True)

    reference_builder = build_full_strap("swept", args.reference_n)
    write_q4_reference_deck(reference_builder, args.reference_n)
    draw_q4_reference_mesh(reference_builder, args.reference_n)
    reference_row = solve_builder(reference_builder, "swept", args.reference_n, material, is_reference=True)
    print(compact(reference_row), flush=True)

    add_reference_errors(rows, reference_row)
    all_rows = rows + [reference_row]
    stem = OUT / f"strap_full_n{'_n'.join(str(n) for n in args.eval_levels)}_q4refn{args.reference_n}_performance"
    write_csv(all_rows, stem.with_suffix(".csv"))
    write_latex(all_rows, stem.with_name(stem.name + "_table.tex"))
    draw_performance(rows, reference_row, stem)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare strap meshes against a swept-Q4 reference mesh.")
    parser.add_argument("--reference-n", type=int, default=REFERENCE_N, help="Swept-Q4 reference refinement level.")
    parser.add_argument("--eval-levels", nargs="+", type=int, default=list(EVAL_LEVELS), help="Levels to compare.")
    return parser.parse_args()


def solve_builder(
    mesh_builder: MeshBuilder,
    mode: str,
    n: int,
    material: PlaneStressMaterial,
    *,
    is_reference: bool = False,
) -> dict[str, float | int | str]:
    mesh = builder_to_solver_mesh(mesh_builder, mode, n)
    start = time.perf_counter()
    result = solve_strap_case(mesh, material)
    elapsed = time.perf_counter() - start
    displacement = np.asarray(result["displacement"], dtype=float)
    loaded = np.asarray(mesh.hole_nodes["right_loaded"], dtype=int)
    mean_uy = float(np.mean(displacement[2 * loaded + 1]))
    q4_count = sum(1 for element in mesh.elements if element.kind == "Q4")
    c5_count = sum(1 for element in mesh.elements if element.kind == "C5")
    as6_count = sum(1 for element in mesh.elements if element.kind == "AS6")
    return {
        "mesh": mesh.metadata["mode"],
        "label": "Q4 + C5/AS6" if mode == "hybrid" else "swept Q4",
        "N": n,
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
        "reaction_error": abs(float(result["total_vertical_reaction"]) - float(result["total_reference_load"]))
        / abs(float(result["total_reference_load"])),
        "hole_boundary_error": float(result["hole_boundary_error"]),
        "hole_area_error": float(result["hole_area_error"]),
        "max_von_mises": float(result["max_von_mises"]),
        "max_loaded_hole_von_mises": float(result["max_loaded_hole_von_mises"]),
        "is_reference": int(is_reference),
    }


def builder_to_solver_mesh(mesh_builder: MeshBuilder, mode: str, n: int) -> Mesh:
    nodes = np.asarray(mesh_builder.nodes, dtype=float)
    elements = tuple(solver_element(kind, conn, nodes) for kind, conn in mesh_builder.elements)
    solver_mode = "hybrid" if mode == "hybrid" else "swept_q4"
    return Mesh(
        nodes=nodes,
        elements=elements,
        hole_nodes=collect_hole_nodes(nodes),
        metadata={
            "mode": solver_mode,
            "N": n,
            "hole_radius": RI,
            "arm_half_width": A,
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
    inner = coords[[0, 2, 4]]
    outer = coords[[1, 3, 5]]
    return np.asarray(
        min(
            (UPPER, RIGHT),
            key=lambda center: float(
                np.mean(np.abs(np.linalg.norm(inner - center, axis=1) - RI))
                + np.mean(np.abs(np.linalg.norm(outer - center, axis=1) - 0.5 * A))
            ),
        ),
        dtype=float,
    )


def collect_hole_nodes(nodes: np.ndarray) -> dict[str, tuple[int, ...]]:
    result = {}
    for label, center in CENTERS.items():
        distances = np.linalg.norm(nodes - center, axis=1)
        ids = np.where(np.abs(distances - RI) <= 1.0e-8)[0]
        if len(ids) < 4:
            raise ValueError(f"{label}: expected at least four boundary nodes, got {len(ids)}")
        angles = np.unwrap(np.arctan2(nodes[ids, 1] - center[1], nodes[ids, 0] - center[0]))
        result[label] = tuple(int(ids[index]) for index in np.argsort(angles))
    return result


def add_reference_errors(rows: list[dict[str, float | int | str]], reference: dict[str, float | int | str]) -> None:
    ref_energy = float(reference["strain_energy"])
    ref_uy = float(reference["loaded_hole_mean_uy"])
    ref_vm = float(reference["max_loaded_hole_von_mises"])
    for row in rows:
        row["err_energy_ref"] = abs(float(row["strain_energy"]) - ref_energy) / abs(ref_energy)
        row["err_loaded_hole_uy_ref"] = abs(float(row["loaded_hole_mean_uy"]) - ref_uy) / abs(ref_uy)
        row["err_loaded_hole_vm_ref"] = abs(float(row["max_loaded_hole_von_mises"]) - ref_vm) / abs(ref_vm)
    reference["err_energy_ref"] = 0.0
    reference["err_loaded_hole_uy_ref"] = 0.0
    reference["err_loaded_hole_vm_ref"] = 0.0


def write_q4_reference_deck(mesh_builder: MeshBuilder, n: int) -> None:
    path = INPUTS / f"strap_full_n{n}_swept_q4_reference_node_connectivity.txt"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"# mesh = strap_full_swept_q4_reference_n{n}\n")
        handle.write("# node_id and element connectivity are 1-based.\n")
        handle.write("[meta]\n")
        handle.write(f"N = {n}\n")
        handle.write(f"hole_radius = {RI:.12g}\n")
        handle.write(f"arm_half_width = {A:.12g}\n")
        handle.write(f"node_count = {len(mesh_builder.nodes)}\n")
        handle.write(f"element_count = {len(mesh_builder.elements)}\n")
        handle.write(f"Q4_elements = {len(mesh_builder.elements)}\n\n")
        handle.write("[nodes]\n# node_id, x, y\n")
        for node_id, (x, y) in enumerate(mesh_builder.nodes, start=1):
            handle.write(f"{node_id}, {x:.12g}, {y:.12g}\n")
        handle.write("\n[elements]\n# element_id, kind, node_ids\n")
        for element_id, (kind, conn) in enumerate(mesh_builder.elements, start=1):
            handle.write(f"{element_id}, {kind}, {' '.join(str(node) for node in conn)}\n")


def draw_q4_reference_mesh(mesh_builder: MeshBuilder, n: int) -> None:
    nodes = np.asarray(mesh_builder.nodes, dtype=float)
    segments = q4_segments(nodes, mesh_builder.elements)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
    for ax, title, xlim, ylim, line_width in (
        (axes[0], f"swept Q4 reference, N={n}", (-0.012, 0.235), (-0.012, 0.235), 0.08),
        (axes[1], "right loaded hole zoom", (0.155, 0.235), (-0.015, 0.075), 0.20),
    ):
        ax.add_collection(LineCollection(segments, colors="#8d8d8d", linewidths=line_width))
        draw_reference_boundaries(ax)
        ax.set_title(f"{title}\n{len(nodes)} nodes, {len(mesh_builder.elements)} elems", fontsize=9)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    stem = OUT / f"strap_full_n{n}_swept_q4_reference_mesh"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def q4_segments(nodes: np.ndarray, elements: list[tuple[str, tuple[int, ...]]]) -> list[np.ndarray]:
    edges: set[tuple[int, int]] = set()
    for kind, conn in elements:
        if kind != "Q4":
            continue
        zero = [node - 1 for node in conn]
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            edge = tuple(sorted((zero[a], zero[b])))
            edges.add(edge)
    return [nodes[list(edge)] for edge in sorted(edges)]


def draw_reference_boundaries(ax) -> None:
    theta_full = np.linspace(0.0, 2.0 * np.pi, 360)
    for center in (LOWER, UPPER, RIGHT):
        ax.plot(center[0] + RI * np.cos(theta_full), center[1] + RI * np.sin(theta_full), color="black", linewidth=0.65)
    theta_top = np.linspace(0.0, np.pi, 220)
    ax.plot(UPPER[0] + A * np.cos(theta_top), UPPER[1] + A * np.sin(theta_top), color="black", linewidth=0.65)
    theta_right = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 220)
    ax.plot(RIGHT[0] + A * np.cos(theta_right), RIGHT[1] + A * np.sin(theta_right), color="black", linewidth=0.65)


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


def draw_performance(rows: list[dict[str, float | int | str]], reference: dict[str, float | int | str], stem: Path) -> None:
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
        label=f"N={int(reference['N'])} swept-Q4 reference",
        zorder=4,
    )
    axes[0].set_ylabel("relative strain-energy error")
    axes[1].set_ylabel("relative loaded-hole displacement error")
    axes[2].set_ylabel("wall time (s)")
    for ax in axes:
        ax.set_xlabel("DOF")
        ax.grid(True, which="both", color="#d8d8d8", linewidth=0.5)
    axes[2].set_xscale("log")
    for ax in axes[:2]:
        ax.set_xticks([100, 300, 1000])
        ax.set_xticklabels(["100", "300", "1000"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", labelsize=8)
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def compact(row: dict[str, float | int | str]) -> dict[str, float | int | str]:
    return {
        "mesh": row["mesh"],
        "N": row["N"],
        "dofs": row["dofs"],
        "elements": row["elements"],
        "time": row["solve_time_s"],
        "U": row["strain_energy"],
        "uy": row["loaded_hole_mean_uy"],
        "reaction_error": row["reaction_error"],
        "is_reference": row["is_reference"],
    }


if __name__ == "__main__":
    main()
