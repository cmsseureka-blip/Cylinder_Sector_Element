from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from plate_element import SolidMaterial, h8_B_matrix, solve_dirichlet, von_mises_3d  # noqa: E402
from lsdyna_sic_ti64_hip_prestress import (  # noqa: E402
    SIC,
    TI64,
    BoxEncapsulation,
    HipProcess,
    MeshSpec,
    StructuredMesh,
    build_mesh,
    estimate_prestress,
    hip_deck_lines,
    write_text,
)


@dataclass(frozen=True)
class ConvergenceCase:
    label: str
    core_divisions_x: int
    core_divisions_y: int
    core_divisions_z: int
    shell_divisions: int

    @property
    def mesh_spec(self) -> MeshSpec:
        return MeshSpec(
            core_divisions_x=self.core_divisions_x,
            core_divisions_y=self.core_divisions_y,
            core_divisions_z=self.core_divisions_z,
            shell_divisions=self.shell_divisions,
        )


GAUSS = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))


def thermal_element_matrices(
    coords: np.ndarray,
    D: np.ndarray,
    alpha: float,
    delta_temp_c: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    ke = np.zeros((24, 24), dtype=float)
    fe = np.zeros(24, dtype=float)
    thermal_strain = np.array(
        [alpha * delta_temp_c, alpha * delta_temp_c, alpha * delta_temp_c, 0.0, 0.0, 0.0],
        dtype=float,
    )
    volume = 0.0
    for xi in GAUSS:
        for eta in GAUSS:
            for zeta in GAUSS:
                B, detJ = h8_B_matrix(coords, xi, eta, zeta)
                ke += detJ * (B.T @ D @ B)
                fe += detJ * (B.T @ D @ thermal_strain)
                volume += detJ
    return ke, fe, float(volume)


def material_data(pid: int) -> tuple[np.ndarray, float]:
    if pid == SIC.pid:
        return SolidMaterial(SIC.young_mpa, SIC.poisson).D, SIC.cte_per_c
    if pid == TI64.pid:
        return SolidMaterial(TI64.young_mpa, TI64.poisson).D, TI64.cte_per_c
    raise ValueError(f"unknown part id: {pid}")


def element_dofs(conn_zero_based: np.ndarray) -> np.ndarray:
    dofs = np.empty(24, dtype=int)
    dofs[0::3] = 3 * conn_zero_based
    dofs[1::3] = 3 * conn_zero_based + 1
    dofs[2::3] = 3 * conn_zero_based + 2
    return dofs


def assemble_thermal_system(
    mesh: StructuredMesh,
    process: HipProcess,
) -> tuple[coo_matrix, np.ndarray, np.ndarray]:
    nodes = np.asarray(mesh.nodes, dtype=float)
    ndof = 3 * len(nodes)
    loads = np.zeros(ndof, dtype=float)
    row_ids: list[int] = []
    col_ids: list[int] = []
    values: list[float] = []
    element_volumes = np.zeros(len(mesh.elements), dtype=float)

    for element_index, (_, pid, conn_one_based) in enumerate(mesh.elements):
        conn = np.asarray(conn_one_based, dtype=int) - 1
        coords = nodes[conn]
        D, alpha = material_data(pid)
        ke, fe, volume = thermal_element_matrices(coords, D, alpha, process.cooling_delta_c)
        dofs = element_dofs(conn)
        loads[dofs] += fe
        element_volumes[element_index] = volume

        rows = np.repeat(dofs, 24)
        cols = np.tile(dofs, 24)
        row_ids.extend(int(row) for row in rows)
        col_ids.extend(int(col) for col in cols)
        values.extend(float(value) for value in ke.ravel())

    stiffness = coo_matrix((values, (row_ids, col_ids)), shape=(ndof, ndof)).tocsr()
    return stiffness, loads, element_volumes


def solve_case(box: BoxEncapsulation, process: HipProcess, case: ConvergenceCase) -> dict[str, float | str]:
    mesh = build_mesh(box, case.mesh_spec)
    stiffness, loads, volumes = assemble_thermal_system(mesh, process)

    prescribed = {
        3 * (mesh.anchor_nodes["xyz"] - 1): 0.0,
        3 * (mesh.anchor_nodes["xyz"] - 1) + 1: 0.0,
        3 * (mesh.anchor_nodes["xyz"] - 1) + 2: 0.0,
        3 * (mesh.anchor_nodes["yz"] - 1) + 1: 0.0,
        3 * (mesh.anchor_nodes["yz"] - 1) + 2: 0.0,
        3 * (mesh.anchor_nodes["z"] - 1) + 2: 0.0,
    }
    result = solve_dirichlet(stiffness, loads, prescribed)
    stress_summary = summarize_stress(mesh, result.displacement, volumes, process)

    core_hx = box.core_x_mm / case.core_divisions_x
    core_hy = box.core_y_mm / case.core_divisions_y
    core_hz = box.core_z_mm / case.core_divisions_z
    shell_h = box.shell_thickness_mm / case.shell_divisions
    return {
        "case": case.label,
        "core_div_x": case.core_divisions_x,
        "core_div_y": case.core_divisions_y,
        "core_div_z": case.core_divisions_z,
        "shell_div": case.shell_divisions,
        "nodes": len(mesh.nodes),
        "elements": len(mesh.elements),
        "sic_elements": sum(1 for _, pid, _ in mesh.elements if pid == SIC.pid),
        "ti64_elements": sum(1 for _, pid, _ in mesh.elements if pid == TI64.pid),
        "h_core_max_mm": max(core_hx, core_hy, core_hz),
        "h_shell_mm": shell_h,
        "max_displacement_mm": float(np.linalg.norm(result.displacement.reshape((-1, 3)), axis=1).max()),
        "reaction_norm_n": float(np.linalg.norm(result.reactions[result.fixed_dofs])),
        **stress_summary,
    }


def summarize_stress(
    mesh: StructuredMesh,
    displacement: np.ndarray,
    volumes: np.ndarray,
    process: HipProcess,
) -> dict[str, float]:
    nodes = np.asarray(mesh.nodes, dtype=float)
    totals = {
        "sic_volume": 0.0,
        "ti64_volume": 0.0,
        "sic_stress": np.zeros(6, dtype=float),
        "ti64_stress": np.zeros(6, dtype=float),
        "sic_vm": 0.0,
        "ti64_vm": 0.0,
        "sic_max_principal": -np.inf,
        "sic_min_principal": np.inf,
        "ti64_max_principal": -np.inf,
        "ti64_min_principal": np.inf,
    }

    for element_index, (_, pid, conn_one_based) in enumerate(mesh.elements):
        conn = np.asarray(conn_one_based, dtype=int) - 1
        coords = nodes[conn]
        dofs = element_dofs(conn)
        D, alpha = material_data(pid)
        B, _ = h8_B_matrix(coords, 0.0, 0.0, 0.0)
        thermal_strain = np.array(
            [alpha * process.cooling_delta_c] * 3 + [0.0, 0.0, 0.0],
            dtype=float,
        )
        strain = B @ displacement[dofs]
        stress = D @ (strain - thermal_strain)
        vm = float(von_mises_3d(stress))
        principal = np.linalg.eigvalsh(
            np.array(
                [
                    [stress[0], stress[3], stress[5]],
                    [stress[3], stress[1], stress[4]],
                    [stress[5], stress[4], stress[2]],
                ],
                dtype=float,
            )
        )
        volume = float(volumes[element_index])
        if pid == SIC.pid:
            key = "sic"
        else:
            key = "ti64"
        totals[f"{key}_volume"] += volume
        totals[f"{key}_stress"] += stress * volume
        totals[f"{key}_vm"] = max(float(totals[f"{key}_vm"]), vm)
        totals[f"{key}_max_principal"] = max(float(totals[f"{key}_max_principal"]), float(principal[-1]))
        totals[f"{key}_min_principal"] = min(float(totals[f"{key}_min_principal"]), float(principal[0]))

    sic_stress = totals["sic_stress"] / float(totals["sic_volume"])
    ti64_stress = totals["ti64_stress"] / float(totals["ti64_volume"])
    sic_hydro = float(np.mean(sic_stress[:3]))
    ti64_hydro = float(np.mean(ti64_stress[:3]))
    return {
        "sic_avg_sx_mpa": float(sic_stress[0]),
        "sic_avg_sy_mpa": float(sic_stress[1]),
        "sic_avg_sz_mpa": float(sic_stress[2]),
        "sic_avg_hydro_mpa": sic_hydro,
        "sic_avg_compression_mpa": -sic_hydro,
        "sic_max_vm_mpa": float(totals["sic_vm"]),
        "sic_max_principal_mpa": float(totals["sic_max_principal"]),
        "sic_min_principal_mpa": float(totals["sic_min_principal"]),
        "ti64_avg_sx_mpa": float(ti64_stress[0]),
        "ti64_avg_sy_mpa": float(ti64_stress[1]),
        "ti64_avg_sz_mpa": float(ti64_stress[2]),
        "ti64_avg_hydro_mpa": ti64_hydro,
        "ti64_max_vm_mpa": float(totals["ti64_vm"]),
        "ti64_max_principal_mpa": float(totals["ti64_max_principal"]),
        "ti64_min_principal_mpa": float(totals["ti64_min_principal"]),
    }


def add_relative_errors(rows: list[dict[str, float | str]]) -> None:
    reference = rows[-1]
    metrics = [
        "sic_avg_sx_mpa",
        "sic_avg_sy_mpa",
        "sic_avg_sz_mpa",
        "sic_avg_hydro_mpa",
        "sic_avg_compression_mpa",
        "sic_max_vm_mpa",
        "ti64_max_vm_mpa",
    ]
    for row in rows:
        for metric in metrics:
            ref = float(reference[metric])
            value = float(row[metric])
            row[f"{metric}_rel_err_vs_fine"] = abs(value - ref) / max(abs(ref), 1.0e-12)


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_convergence(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = np.array([float(row["h_core_max_mm"]) for row in rows], dtype=float)
    sx = np.array([float(row["sic_avg_sx_mpa"]) for row in rows], dtype=float)
    sy = np.array([float(row["sic_avg_sy_mpa"]) for row in rows], dtype=float)
    sz = np.array([float(row["sic_avg_sz_mpa"]) for row in rows], dtype=float)
    compression = np.array([float(row["sic_avg_compression_mpa"]) for row in rows], dtype=float)
    err = np.array([float(row["sic_avg_compression_mpa_rel_err_vs_fine"]) for row in rows], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    axes[0].plot(h, -sx, "o-", label="-avg sx")
    axes[0].plot(h, -sy, "s-", label="-avg sy")
    axes[0].plot(h, -sz, "^-", label="-avg sz")
    axes[0].plot(h, compression, "d-", label="hydro compression")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("max core element size [mm]")
    axes[0].set_ylabel("SiC compression [MPa]")
    axes[0].set_title("SiC prestress convergence")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].loglog(h, np.maximum(err, 1.0e-12), "o-")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("max core element size [mm]")
    axes[1].set_ylabel("relative error vs finest")
    axes[1].set_title("Hydrostatic compression error")
    axes[1].grid(True, alpha=0.3, which="both")
    fig.savefig(path, dpi=180)


def write_case_decks(out_dir: Path, box: BoxEncapsulation, process: HipProcess, cases: list[ConvergenceCase]) -> None:
    deck_dir = out_dir / "lsdyna_mesh_decks"
    for case in cases:
        mesh = build_mesh(box, case.mesh_spec)
        write_text(deck_dir / f"hip_prestress_{case.label}.k", hip_deck_lines(mesh, process))


def print_table(rows: list[dict[str, float | str]]) -> None:
    print("case      h_core  nodes  elems   SiC avg sx/sy/sz [MPa]        hyd comp  err")
    for row in rows:
        print(
            f"{row['case']:<8} "
            f"{float(row['h_core_max_mm']):>6.2f} "
            f"{int(row['nodes']):>6d} "
            f"{int(row['elements']):>6d} "
            f"{float(row['sic_avg_sx_mpa']):>9.2f} "
            f"{float(row['sic_avg_sy_mpa']):>9.2f} "
            f"{float(row['sic_avg_sz_mpa']):>9.2f} "
            f"{float(row['sic_avg_compression_mpa']):>9.2f} "
            f"{float(row['sic_avg_compression_mpa_rel_err_vs_fine']):>8.3%}"
        )


def main() -> None:
    box = BoxEncapsulation()
    process = HipProcess()
    out_dir = ROOT / "output" / "sic_ti64_hip_mesh_convergence"
    cases = [
        ConvergenceCase("coarse", 4, 4, 2, 1),
        ConvergenceCase("medium", 6, 6, 3, 1),
        ConvergenceCase("base", 8, 8, 4, 2),
        ConvergenceCase("fine", 10, 10, 5, 2),
        ConvergenceCase("finer", 12, 12, 6, 2),
    ]

    rows: list[dict[str, float | str]] = []
    for case in cases:
        print(f"running {case.label} mesh ...")
        rows.append(solve_case(box, process, case))

    add_relative_errors(rows)
    write_csv(out_dir / "hip_mesh_convergence.csv", rows)
    plot_convergence(out_dir / "hip_mesh_convergence.png", rows)
    write_case_decks(out_dir, box, process, cases)

    estimate_rows = estimate_prestress(box, SIC, TI64, process)
    write_text(
        out_dir / "closed_form_estimate.txt",
        [
            "Closed-form directional force-balance estimate, compression is negative.",
            *[
                f"{row['axis']}: SiC {float(row['sic_stress_mpa']):.3f} MPa, "
                f"Ti64 {float(row['ti64_stress_mpa']):.3f} MPa"
                for row in estimate_rows
            ],
        ],
    )

    print()
    print_table(rows)
    print()
    print(f"saved: {out_dir / 'hip_mesh_convergence.csv'}")
    print(f"saved: {out_dir / 'hip_mesh_convergence.png'}")
    print(f"saved LS-DYNA decks: {out_dir / 'lsdyna_mesh_decks'}")


if __name__ == "__main__":
    main()
