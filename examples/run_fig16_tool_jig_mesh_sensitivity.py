from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_fig16_tool_jig_comparison import (
    OUT,
    build_tool_jig_mesh,
    draw_mesh_pair,
    draw_stress_pair,
    solve_tool_jig,
)
from plate_element.material import PlaneStressMaterial


@dataclass(frozen=True)
class MeshProfile:
    name: str
    label: str
    cap_multiplier: float
    x_divisions_multiplier: int
    radial_power: float

    def cap_subdivisions(self, n_layers: int) -> int:
        return max(1, int(round(self.cap_multiplier * n_layers)))


PROFILES = (
    MeshProfile("coarse_rect", "coarse straight strips", 0.5, 3, 1.0),
    MeshProfile("balanced", "balanced baseline", 0.5, 6, 1.0),
    MeshProfile("slot_radial", "slot-side radial grading", 0.5, 6, 1.8),
    MeshProfile("arc_refined", "refined circular boundary", 1.0, 6, 1.0),
    MeshProfile("square_arc", "square-like plus arc refined", 1.0, 8, 1.3),
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    stored = {}
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.3)
    for profile in PROFILES:
        for n_layers in (1, 2, 4, 8):
            for mode in ("all_q4", "hybrid"):
                mesh = build_tool_jig_mesh(
                    mode=mode,
                    n_layers=n_layers,
                    cap_subdivisions_per_side=profile.cap_subdivisions(n_layers),
                    x_divisions_multiplier=profile.x_divisions_multiplier,
                    radial_power=profile.radial_power,
                )
                result = solve_tool_jig(mesh, material)
                row = flatten_result(result, profile)
                rows.append(row)
                if n_layers == 4:
                    stored[(profile.name, mode)] = (mesh, result["displacement"], material)
                print(row)

    reference_rows = run_internal_reference(material)
    write_csv(reference_rows, OUT / "fig16_tool_jig_internal_reference_N16.csv")
    add_pairwise_differences(rows)
    add_reference_errors(rows, reference_rows)
    write_csv(rows, OUT / "fig16_tool_jig_mesh_sensitivity.csv")
    write_csv(rows, OUT / "fig16_tool_jig_mesh_sensitivity_with_ref_errors.csv")
    write_latex(rows, OUT / "fig16_tool_jig_mesh_sensitivity_table.tex")
    draw_metric_curves(rows, OUT / "fig16_tool_jig_mesh_sensitivity_energy", metric="strain_energy")
    draw_metric_curves(rows, OUT / "fig16_tool_jig_mesh_sensitivity_vA", metric="v_A")
    draw_ratio_bars(rows, OUT / "fig16_tool_jig_mesh_sensitivity_hybrid_ratios")
    draw_reference_error_bars(rows, OUT / "fig16_tool_jig_mesh_sensitivity_reference_errors")
    for profile in PROFILES:
        draw_mesh_pair(
            stored[(profile.name, "all_q4")][0],
            stored[(profile.name, "hybrid")][0],
            OUT / f"fig16_tool_jig_mesh_{profile.name}_N4",
        )
    draw_stress_pair(
        stored[("square_arc", "all_q4")][0],
        stored[("square_arc", "all_q4")][1],
        stored[("square_arc", "hybrid")][0],
        stored[("square_arc", "hybrid")][1],
        stored[("square_arc", "hybrid")][2],
        OUT / "fig16_tool_jig_stress_square_arc_N4_nu03",
    )


def run_internal_reference(material: PlaneStressMaterial) -> list[dict[str, float | int | str]]:
    rows = []
    reference_profile = MeshProfile("square_arc_reference", "internal fine reference", 1.0, 8, 1.3)
    for mode in ("all_q4", "hybrid"):
        mesh = build_tool_jig_mesh(
            mode=mode,
            n_layers=16,
            cap_subdivisions_per_side=reference_profile.cap_subdivisions(16),
            x_divisions_multiplier=reference_profile.x_divisions_multiplier,
            radial_power=reference_profile.radial_power,
        )
        result = solve_tool_jig(mesh, material)
        rows.append(flatten_result(result, reference_profile))
    return rows


def flatten_result(result: dict, profile: MeshProfile) -> dict[str, float | int | str]:
    return {
        "profile": profile.name,
        "profile_label": profile.label,
        "mesh": str(result["mesh"]),
        "nu": float(result["nu"]),
        "N": int(result["N"]),
        "cap_subdivisions_per_side": profile.cap_subdivisions(int(result["N"])),
        "x_divisions_multiplier": profile.x_divisions_multiplier,
        "radial_power": profile.radial_power,
        "nodes": int(result["nodes"]),
        "dofs": int(result["dofs"]),
        "q4_elements": int(result["q4_elements"]),
        "transition_elements": int(result["transition_elements"]),
        "u_A": float(result["u_A"]),
        "v_A": float(result["v_A"]),
        "strain_energy": float(result["strain_energy"]),
        "max_von_mises": float(result["max_von_mises"]),
    }


def add_pairwise_differences(rows: list[dict[str, float | int | str]]) -> None:
    lookup = {
        (str(row["profile"]), int(row["N"]), str(row["mesh"])): row
        for row in rows
    }
    for row in rows:
        pair = lookup[(str(row["profile"]), int(row["N"]), "all_q4")]
        row["energy_ratio_to_all_q4"] = float(row["strain_energy"]) / float(pair["strain_energy"])
        row["abs_vA_ratio_to_all_q4"] = abs(float(row["v_A"])) / abs(float(pair["v_A"]))
        row["max_vm_ratio_to_all_q4"] = float(row["max_von_mises"]) / float(pair["max_von_mises"])


def add_reference_errors(
    rows: list[dict[str, float | int | str]],
    reference_rows: list[dict[str, float | int | str]],
) -> None:
    reference = next(row for row in reference_rows if row["mesh"] in {"hybrid", "t6"})
    ref_v = abs(float(reference["v_A"]))
    ref_energy = float(reference["strain_energy"])
    ref_vm = float(reference["max_von_mises"])
    for row in rows:
        row["err_vA_ref"] = abs(abs(float(row["v_A"])) - ref_v) / ref_v
        row["err_energy_ref"] = abs(float(row["strain_energy"]) - ref_energy) / ref_energy
        row["err_max_vm_ref"] = abs(float(row["max_von_mises"]) - ref_vm) / ref_vm


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{llrrrrrrr}",
        r"\hline",
        r"Profile & Mesh & $N$ & DOF & $n_\phi$ & $u_A$ & $v_A$ & Energy & $E/E_{\rm Q4}$ \\",
        r"\hline",
    ]
    for row in rows:
        profile = str(row["profile"]).replace("_", r"\_")
        mesh = str(row["mesh"]).replace("_", r"\_")
        lines.append(
            f"{profile} & {mesh} & {int(row['N'])} & {int(row['dofs'])} & "
            f"{int(row['cap_subdivisions_per_side'])} & {float(row['u_A']):.3e} & "
            f"{float(row['v_A']):.3e} & {float(row['strain_energy']):.3e} & "
            f"{float(row['energy_ratio_to_all_q4']):.3f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def draw_metric_curves(rows: list[dict[str, float | int | str]], stem: Path, *, metric: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    for profile in PROFILES:
        for mode, marker, linestyle in (("all_q4", "o", "--"), ("hybrid", "s", "-")):
            selected = [
                row
                for row in rows
                if row["profile"] == profile.name and row["mesh"] == mode
            ]
            selected.sort(key=lambda row: int(row["dofs"]))
            dofs = np.asarray([float(row["dofs"]) for row in selected])
            values = np.asarray([abs(float(row[metric])) for row in selected])
            ax.loglog(dofs, values, marker=marker, linestyle=linestyle, label=f"{profile.name} {mode}")
    ax.set_xlabel("displacement DOF")
    ax.set_ylabel(metric.replace("_", " "))
    ax.grid(True, which="both", color="#dddddd", linewidth=0.6)
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_ratio_bars(rows: list[dict[str, float | int | str]], stem: Path) -> None:
    n_layers = 4
    hybrid_rows = [
        row
        for row in rows
        if int(row["N"]) == n_layers and row["mesh"] == "hybrid"
    ]
    hybrid_rows.sort(key=lambda row: [profile.name for profile in PROFILES].index(str(row["profile"])))
    x = np.arange(len(hybrid_rows))
    width = 0.26
    fig, ax = plt.subplots(figsize=(6.3, 3.4), constrained_layout=True)
    ax.bar(x - width, [float(row["energy_ratio_to_all_q4"]) for row in hybrid_rows], width, label="energy")
    ax.bar(x, [float(row["abs_vA_ratio_to_all_q4"]) for row in hybrid_rows], width, label=r"$|v_A|$")
    ax.bar(x + width, [float(row["max_vm_ratio_to_all_q4"]) for row in hybrid_rows], width, label="max VM")
    ax.axhline(1.0, color="#222222", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(row["profile"]).replace("_", "\n") for row in hybrid_rows], fontsize=8)
    ax.set_ylabel("hybrid / all-Q4, same node set")
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.6)
    ax.legend(fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_reference_error_bars(rows: list[dict[str, float | int | str]], stem: Path) -> None:
    selected = [
        row
        for row in rows
        if int(row["N"]) == 8 and row["mesh"] == "hybrid"
    ]
    selected.sort(key=lambda row: [profile.name for profile in PROFILES].index(str(row["profile"])))
    x = np.arange(len(selected))
    width = 0.26
    fig, ax = plt.subplots(figsize=(6.3, 3.4), constrained_layout=True)
    ax.bar(x - width, [100.0 * float(row["err_energy_ref"]) for row in selected], width, label="energy")
    ax.bar(x, [100.0 * float(row["err_vA_ref"]) for row in selected], width, label=r"$|v_A|$")
    ax.bar(x + width, [100.0 * float(row["err_max_vm_ref"]) for row in selected], width, label="max VM")
    ax.set_xticks(x)
    ax.set_xticklabels([str(row["profile"]).replace("_", "\n") for row in selected], fontsize=8)
    ax.set_ylabel("error to internal fine reference (%)")
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.6)
    ax.legend(fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
