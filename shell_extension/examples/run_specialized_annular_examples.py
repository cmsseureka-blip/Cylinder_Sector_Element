from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from plate_element import solve_dirichlet  # noqa: E402
from shell_extension import (  # noqa: E402
    MindlinShellMaterial,
    annular_sector_trig_shell_mesh,
    assemble_shell_stiffness,
    shell_element_results,
    variable_transverse_pressure_load,
)
from run_shell_patch_and_benchmarks import (  # noqa: E402
    annular_plate_boundary_conditions,
    draw_mesh,
    outer_fourier_amplitude,
    outer_mean_displacement,
)


OUT_DIR = ROOT / "output" / "shell_extension" / "specialized_annular_examples"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bending_field = solve_kirchhoff_bending_field_example()
    write_csv([bending_field["summary"]], OUT_DIR / "kirchhoff_bending_field.csv")
    write_summary_table(
        [bending_field["summary"]],
        OUT_DIR / "kirchhoff_bending_field_table.tex",
        "Case",
        ["dof", "relative_curvature_error", "normalized_shear_residual"],
    )
    plot_field(
        bending_field["mesh"],
        bending_field["displacement"],
        OUT_DIR / "kirchhoff_bending_field.png",
        "prescribed Kirchhoff bending field",
        annotations="bending",
    )
    plot_kirchhoff_bending_setup(OUT_DIR / "kirchhoff_bending_field_setup.png")

    bending_convergence = run_kirchhoff_bending_field_convergence()
    write_csv(bending_convergence, OUT_DIR / "kirchhoff_bending_field_convergence.csv")
    write_bending_field_convergence_table(
        bending_convergence,
        OUT_DIR / "kirchhoff_bending_field_convergence_table.tex",
    )
    plot_bending_field_convergence(
        bending_convergence,
        OUT_DIR / "kirchhoff_bending_field_convergence.png",
    )

    cantilever = solve_sector_cantilever_example()
    write_csv([cantilever["summary"]], OUT_DIR / "sector_cantilever_edge_load.csv")
    write_summary_table(
        [cantilever["summary"]],
        OUT_DIR / "sector_cantilever_edge_load_table.tex",
        "Case",
        ["angle_degrees", "dof", "loaded_edge_mean_w", "loaded_edge_max_w"],
    )
    plot_field(
        cantilever["mesh"],
        cantilever["displacement"],
        OUT_DIR / "sector_cantilever_edge_load_field.png",
        "curved sector cantilever under radial-edge line load",
        annotations="cantilever",
    )
    plot_sector_cantilever_setup(OUT_DIR / "sector_cantilever_setup.png")

    angle_sweep = run_sector_angle_cantilever_sweep()
    write_csv(angle_sweep, OUT_DIR / "sector_angle_cantilever_sweep.csv")
    write_angle_sweep_table(angle_sweep, OUT_DIR / "sector_angle_cantilever_sweep_table.tex")
    plot_angle_sweep(angle_sweep, OUT_DIR / "sector_angle_cantilever_sweep.png")

    cantilever_convergence = run_sector_cantilever_reference_convergence()
    write_csv(cantilever_convergence, OUT_DIR / "sector_cantilever_reference_convergence.csv")
    write_reference_convergence_table(
        cantilever_convergence,
        OUT_DIR / "sector_cantilever_reference_convergence_table.tex",
        "Mean loaded-edge $w$",
    )
    plot_reference_convergence(
        cantilever_convergence,
        OUT_DIR / "sector_cantilever_reference_convergence.png",
        "sector cantilever reference convergence",
    )

    radial_band = solve_radial_band_pressure_example()
    write_csv([radial_band["summary"]], OUT_DIR / "radial_band_pressure.csv")
    write_summary_table(
        [radial_band["summary"]],
        OUT_DIR / "radial_band_pressure_table.tex",
        "Case",
        ["dof", "outer_mean_w", "max_w", "pressure_resultant"],
    )
    plot_radial_band_pressure(
        radial_band["mesh"],
        radial_band["displacement"],
        radial_band["pressure_function"],
        OUT_DIR / "radial_band_pressure_field.png",
    )
    plot_radial_band_pressure_setup(OUT_DIR / "radial_band_pressure_setup.png")

    radial_convergence = run_radial_band_reference_convergence()
    write_csv(radial_convergence, OUT_DIR / "radial_band_reference_convergence.csv")
    write_reference_convergence_table(
        radial_convergence,
        OUT_DIR / "radial_band_reference_convergence_table.tex",
        "Max $w$",
    )
    plot_reference_convergence(
        radial_convergence,
        OUT_DIR / "radial_band_reference_convergence.png",
        "radial pressure-band reference convergence",
    )

    mode_sweep = run_harmonic_mode_resolution_sweep()
    write_csv(mode_sweep, OUT_DIR / "harmonic_mode_resolution_sweep.csv")
    write_mode_sweep_table(mode_sweep, OUT_DIR / "harmonic_mode_resolution_sweep_table.tex")
    plot_mode_sweep(mode_sweep, OUT_DIR / "harmonic_mode_resolution_sweep.png")
    plot_harmonic_mode_resolution_setup(OUT_DIR / "harmonic_mode_resolution_setup.png")

    print("specialized annular examples")
    print(
        "kirchhoff bending field "
        f"dof={bending_field['summary']['dof']} "
        f"curv_rel={bending_field['summary']['relative_curvature_error']:.3e} "
        f"shear_res={bending_field['summary']['normalized_shear_residual']:.3e}"
    )
    print("kirchhoff bending field convergence")
    for row in bending_convergence:
        print(
            f"nr={row['radial_divisions']:>2d} nt={row['angular_divisions']:>2d} "
            f"dof={row['dof']:>5d} curv_rel={row['relative_curvature_error']:.3e} "
            f"shear_res={row['normalized_shear_residual']:.3e}"
        )
    print(
        "sector cantilever "
        f"dof={cantilever['summary']['dof']} "
        f"mean_w={cantilever['summary']['loaded_edge_mean_w']:.6e}"
    )
    print("sector angle sweep")
    for row in angle_sweep:
        print(
            f"angle={row['angle_degrees']:>6.1f} dof={row['dof']:>5d} "
            f"mean_w={row['loaded_edge_mean_w']:.6e}"
        )
    print("sector cantilever reference convergence")
    for row in cantilever_convergence:
        print(
            f"nr={row['radial_divisions']:>2d} nt={row['angular_divisions']:>2d} "
            f"dof={row['dof']:>5d} rel={row['relative_error']:.3e}"
        )
    print(
        "radial pressure band "
        f"dof={radial_band['summary']['dof']} "
        f"max_w={radial_band['summary']['max_w']:.6e}"
    )
    print("radial pressure band reference convergence")
    for row in radial_convergence:
        print(
            f"nr={row['radial_divisions']:>2d} nt={row['angular_divisions']:>2d} "
            f"dof={row['dof']:>5d} rel={row['relative_error']:.3e}"
        )
    print("harmonic mode resolution")
    for row in mode_sweep:
        print(
            f"mode={row['mode']:>2d} coarse_amp={row['coarse_amplitude']:.6e} "
            f"ref_amp={row['reference_amplitude']:.6e} "
            f"rel={row['relative_amplitude_error']:.3e}"
        )
    print(OUT_DIR)


def solve_kirchhoff_bending_field_example() -> dict[str, object]:
    material = MindlinShellMaterial(young_modulus=1.0e6, poisson_ratio=0.3, thickness=0.025)
    target_curvature = np.array([2.5e-2, -1.5e-2, 1.2e-2], dtype=float)
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        radial_divisions=6,
        angular_divisions=28,
        theta_start=np.deg2rad(15.0),
        theta_end=np.deg2rad(135.0),
    )
    displacement = kirchhoff_bending_field_displacement(mesh, target_curvature)
    metrics = kirchhoff_bending_field_metrics(mesh, displacement, material, target_curvature)
    summary = {
        "case": "prescribed Kirchhoff bending field",
        "radial_divisions": 6,
        "angular_divisions": 28,
        "dof": mesh.dofs_per_node * len(mesh.nodes),
        **metrics,
    }
    return {"mesh": mesh, "displacement": displacement, "summary": summary}


def run_kirchhoff_bending_field_convergence() -> list[dict[str, float | int | str]]:
    material = MindlinShellMaterial(young_modulus=1.0e6, poisson_ratio=0.3, thickness=0.025)
    target_curvature = np.array([2.5e-2, -1.5e-2, 1.2e-2], dtype=float)
    rows: list[dict[str, float | int | str]] = []
    for radial_divisions, angular_divisions in [(1, 4), (2, 8), (4, 16), (6, 28), (8, 36)]:
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=0.45,
            outer_radius=1.0,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=np.deg2rad(15.0),
            theta_end=np.deg2rad(135.0),
        )
        displacement = kirchhoff_bending_field_displacement(mesh, target_curvature)
        metrics = kirchhoff_bending_field_metrics(mesh, displacement, material, target_curvature)
        rows.append(
            {
                "case": "prescribed Kirchhoff bending field",
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                **metrics,
            }
        )
    return rows


def kirchhoff_bending_field_displacement(
    mesh,
    target_curvature: np.ndarray,
) -> np.ndarray:
    kx, ky, kxy = np.asarray(target_curvature, dtype=float)
    cross = 0.5 * kxy
    displacement = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    for node_id, xy in enumerate(mesh.nodes[:, :2]):
        x, y = xy
        base = mesh.dofs_per_node * node_id
        displacement[base + 2] = -0.5 * kx * x * x - 0.5 * ky * y * y - cross * x * y
        displacement[base + 3] = kx * x + cross * y
        displacement[base + 4] = ky * y + cross * x
    return displacement


def kirchhoff_bending_field_metrics(
    mesh,
    displacement: np.ndarray,
    material: MindlinShellMaterial,
    target_curvature: np.ndarray,
) -> dict[str, float]:
    results = shell_element_results(mesh, displacement, material)
    curvature = np.asarray(results["curvature"], dtype=float)
    shear = np.asarray(results["shear_strain"], dtype=float)
    membrane = np.asarray(results["membrane_strain"], dtype=float)

    target = np.asarray(target_curvature, dtype=float)
    curvature_norm = max(float(np.linalg.norm(target)), 1.0e-30)
    center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float)
    outer_radius = float(np.max(np.linalg.norm(mesh.nodes[:, :2] - center.reshape(1, 2), axis=1)))

    curvature_error = curvature - target.reshape(1, 3)
    rms_curvature_error = float(np.sqrt(np.mean(np.sum(curvature_error**2, axis=1))))
    max_curvature_error = float(np.max(np.linalg.norm(curvature_error, axis=1)))
    rms_shear = float(np.sqrt(np.mean(np.sum(shear**2, axis=1))))
    max_shear = float(np.max(np.linalg.norm(shear, axis=1)))
    rms_membrane = float(np.sqrt(np.mean(np.sum(membrane**2, axis=1))))

    return {
        "target_kappa_x": float(target[0]),
        "target_kappa_y": float(target[1]),
        "target_kappa_xy": float(target[2]),
        "relative_curvature_error": rms_curvature_error / curvature_norm,
        "max_relative_curvature_error": max_curvature_error / curvature_norm,
        "normalized_shear_residual": rms_shear / (curvature_norm * outer_radius),
        "max_normalized_shear_residual": max_shear / (curvature_norm * outer_radius),
        "rms_membrane_strain": rms_membrane,
    }


def solve_sector_cantilever_example() -> dict[str, object]:
    material = MindlinShellMaterial(young_modulus=1.0e6, poisson_ratio=0.3, thickness=0.04)
    angle = np.deg2rad(105.0)
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        radial_divisions=6,
        angular_divisions=28,
        theta_start=0.0,
        theta_end=angle,
    )
    K = assemble_shell_stiffness(mesh, material)
    loads = radial_edge_transverse_line_load(mesh, "theta_end", load_per_length=1.0)
    result = solve_dirichlet(K, loads, clamp_node_set(mesh, "theta_start"))
    loaded = np.asarray(mesh.node_sets["theta_end"], dtype=int)
    w = result.displacement[2:: mesh.dofs_per_node]
    summary = {
        "case": "sector cantilever edge load",
        "angle_degrees": np.rad2deg(angle),
        "radial_divisions": 6,
        "angular_divisions": 28,
        "dof": mesh.dofs_per_node * len(mesh.nodes),
        "loaded_edge_mean_w": float(np.mean(w[loaded])),
        "loaded_edge_max_w": float(np.max(w[loaded])),
        "loaded_edge_min_w": float(np.min(w[loaded])),
    }
    return {"mesh": mesh, "displacement": result.displacement, "summary": summary}


def run_sector_angle_cantilever_sweep() -> list[dict[str, float | int | str]]:
    material = MindlinShellMaterial(young_modulus=1.0e6, poisson_ratio=0.3, thickness=0.04)
    rows: list[dict[str, float | int | str]] = []
    for angle_degrees in [15.0, 30.0, 60.0, 90.0, 120.0, 180.0]:
        angular_divisions = max(4, int(round(angle_degrees / 4.0)))
        angle = np.deg2rad(angle_degrees)
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=0.45,
            outer_radius=1.0,
            radial_divisions=4,
            angular_divisions=angular_divisions,
            theta_start=0.0,
            theta_end=angle,
        )
        K = assemble_shell_stiffness(mesh, material)
        loads = radial_edge_transverse_line_load(mesh, "theta_end", load_per_length=1.0)
        result = solve_dirichlet(K, loads, clamp_node_set(mesh, "theta_start"))
        loaded = np.asarray(mesh.node_sets["theta_end"], dtype=int)
        w = result.displacement[2:: mesh.dofs_per_node]
        rows.append(
            {
                "angle_degrees": angle_degrees,
                "radial_divisions": 4,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "loaded_edge_mean_w": float(np.mean(w[loaded])),
                "loaded_edge_max_w": float(np.max(w[loaded])),
            }
        )
    return rows


def run_sector_cantilever_reference_convergence() -> list[dict[str, float | int | str]]:
    material = MindlinShellMaterial(young_modulus=1.0e6, poisson_ratio=0.3, thickness=0.04)
    angle = np.deg2rad(105.0)
    reference_mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        radial_divisions=8,
        angular_divisions=40,
        theta_start=0.0,
        theta_end=angle,
    )
    reference_u = solve_sector_cantilever(reference_mesh, material)
    reference_value = loaded_edge_mean_w(reference_mesh, reference_u, "theta_end")
    rows: list[dict[str, float | int | str]] = []
    for radial_divisions, angular_divisions in [(2, 8), (3, 12), (4, 18), (6, 28)]:
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=0.45,
            outer_radius=1.0,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=0.0,
            theta_end=angle,
        )
        displacement = solve_sector_cantilever(mesh, material)
        value = loaded_edge_mean_w(mesh, displacement, "theta_end")
        rows.append(
            {
                "case": "sector cantilever",
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "quantity": value,
                "reference_quantity": reference_value,
                "relative_error": abs(value - reference_value)
                / max(abs(reference_value), 1.0e-30),
            }
        )
    return rows


def solve_sector_cantilever(mesh, material: MindlinShellMaterial) -> np.ndarray:
    K = assemble_shell_stiffness(mesh, material)
    loads = radial_edge_transverse_line_load(mesh, "theta_end", load_per_length=1.0)
    return solve_dirichlet(K, loads, clamp_node_set(mesh, "theta_start")).displacement


def loaded_edge_mean_w(mesh, displacement: np.ndarray, edge_name: str) -> float:
    nodes = np.asarray(mesh.node_sets[edge_name], dtype=int)
    w = np.asarray(displacement, dtype=float)[2:: mesh.dofs_per_node]
    return float(np.mean(w[nodes]))


def solve_radial_band_pressure_example() -> dict[str, object]:
    material = MindlinShellMaterial(young_modulus=1.0e6, poisson_ratio=0.3, thickness=0.035)
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        radial_divisions=8,
        angular_divisions=48,
        theta_start=0.0,
        theta_end=2.0 * np.pi,
    )

    pressure = radial_band_pressure_function()

    K = assemble_shell_stiffness(mesh, material)
    loads = variable_transverse_pressure_load(mesh, pressure, quadrature_order=4)
    result = solve_dirichlet(K, loads, annular_plate_boundary_conditions(mesh))
    w = result.displacement[2:: mesh.dofs_per_node]
    summary = {
        "case": "full annulus radial pressure band",
        "radial_divisions": 8,
        "angular_divisions": 48,
        "dof": mesh.dofs_per_node * len(mesh.nodes),
        "outer_mean_w": outer_mean_displacement(mesh, result.displacement),
        "max_w": float(np.max(w)),
        "pressure_resultant": float(np.sum(loads[2:: mesh.dofs_per_node])),
    }
    return {
        "mesh": mesh,
        "displacement": result.displacement,
        "pressure_function": pressure,
        "summary": summary,
    }


def run_radial_band_reference_convergence() -> list[dict[str, float | int | str]]:
    material = MindlinShellMaterial(young_modulus=1.0e6, poisson_ratio=0.3, thickness=0.035)
    pressure = radial_band_pressure_function()
    reference_mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        radial_divisions=10,
        angular_divisions=60,
        theta_start=0.0,
        theta_end=2.0 * np.pi,
    )
    reference_u = solve_full_annulus_pressure(reference_mesh, material, pressure)
    reference_value = max_transverse_displacement(reference_mesh, reference_u)
    rows: list[dict[str, float | int | str]] = []
    for radial_divisions, angular_divisions in [(3, 18), (4, 24), (6, 36), (8, 48)]:
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=0.45,
            outer_radius=1.0,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=0.0,
            theta_end=2.0 * np.pi,
        )
        displacement = solve_full_annulus_pressure(mesh, material, pressure)
        value = max_transverse_displacement(mesh, displacement)
        rows.append(
            {
                "case": "radial pressure band",
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "quantity": value,
                "reference_quantity": reference_value,
                "relative_error": abs(value - reference_value)
                / max(abs(reference_value), 1.0e-30),
            }
        )
    return rows


def radial_band_pressure_function():
    def pressure(x: float, y: float) -> float:
        radius = np.hypot(x, y)
        return 1.0 + 2.5 * np.exp(-((radius - 0.72) / 0.065) ** 2)

    return pressure


def max_transverse_displacement(mesh, displacement: np.ndarray) -> float:
    w = np.asarray(displacement, dtype=float)[2:: mesh.dofs_per_node]
    return float(np.max(w))


def run_harmonic_mode_resolution_sweep() -> list[dict[str, float | int | str]]:
    material = MindlinShellMaterial(young_modulus=1.0e6, poisson_ratio=0.3, thickness=0.035)
    inner_radius = 0.45
    outer_radius = 1.0
    rows: list[dict[str, float | int | str]] = []
    for mode in [1, 2, 3, 4, 5, 6]:
        pressure = harmonic_pressure_function(mode, modulation=0.30)
        coarse_mesh = annular_sector_trig_shell_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            radial_divisions=3,
            angular_divisions=18,
            theta_start=0.0,
            theta_end=2.0 * np.pi,
        )
        reference_mesh = annular_sector_trig_shell_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            radial_divisions=6,
            angular_divisions=54,
            theta_start=0.0,
            theta_end=2.0 * np.pi,
        )
        coarse_u = solve_full_annulus_pressure(coarse_mesh, material, pressure)
        reference_u = solve_full_annulus_pressure(reference_mesh, material, pressure)
        coarse_amp = outer_fourier_amplitude(coarse_mesh, coarse_u, mode)
        reference_amp = outer_fourier_amplitude(reference_mesh, reference_u, mode)
        rows.append(
            {
                "mode": mode,
                "coarse_radial_divisions": 3,
                "coarse_angular_divisions": 18,
                "coarse_dof": coarse_mesh.dofs_per_node * len(coarse_mesh.nodes),
                "reference_radial_divisions": 6,
                "reference_angular_divisions": 54,
                "reference_dof": reference_mesh.dofs_per_node * len(reference_mesh.nodes),
                "coarse_amplitude": coarse_amp,
                "reference_amplitude": reference_amp,
                "relative_amplitude_error": abs(coarse_amp - reference_amp)
                / max(abs(reference_amp), 1.0e-30),
            }
        )
    return rows


def harmonic_pressure_function(mode: int, modulation: float):
    def pressure(x: float, y: float) -> float:
        theta = np.arctan2(y, x)
        return 1.0 + modulation * np.cos(mode * theta)

    return pressure


def solve_full_annulus_pressure(mesh, material: MindlinShellMaterial, pressure_function) -> np.ndarray:
    K = assemble_shell_stiffness(mesh, material)
    loads = variable_transverse_pressure_load(mesh, pressure_function, quadrature_order=4)
    result = solve_dirichlet(K, loads, annular_plate_boundary_conditions(mesh))
    return result.displacement


def radial_edge_transverse_line_load(
    mesh,
    edge_name: str,
    load_per_length: float,
) -> np.ndarray:
    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    nodes = np.asarray(mesh.node_sets[edge_name], dtype=int)
    coords = mesh.nodes[nodes]
    radii = np.linalg.norm(coords[:, :2] - np.asarray(mesh.metadata["center"]), axis=1)
    order = np.argsort(radii)
    sorted_nodes = nodes[order]
    sorted_coords = coords[order]
    for a, b in zip(sorted_nodes[:-1], sorted_nodes[1:]):
        length = float(np.linalg.norm(mesh.nodes[int(b), :2] - mesh.nodes[int(a), :2]))
        loads[mesh.dofs_per_node * int(a) + 2] += load_per_length * length / 2.0
        loads[mesh.dofs_per_node * int(b) + 2] += load_per_length * length / 2.0
    return loads


def clamp_node_set(mesh, node_set: str) -> dict[int, float]:
    prescribed: dict[int, float] = {}
    for node_id in mesh.node_sets[node_set]:
        base = mesh.dofs_per_node * int(node_id)
        for offset in range(mesh.dofs_per_node):
            prescribed[base + offset] = 0.0
    return prescribed


def plot_kirchhoff_bending_setup(path: Path) -> None:
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        radial_divisions=2,
        angular_divisions=8,
        theta_start=np.deg2rad(15.0),
        theta_end=np.deg2rad(135.0),
    )
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    draw_mesh(ax, mesh, color="#7f7f7f", linewidth=0.45, alpha=0.85)
    for name in ["inner", "outer", "theta_start", "theta_end"]:
        ids = mesh.node_sets[name]
        ax.plot(mesh.nodes[ids, 0], mesh.nodes[ids, 1], color="#546e7a", linewidth=1.5)
    sample_nodes = mesh.nodes[:: max(1, len(mesh.nodes) // 12), :2]
    for x, y in sample_nodes:
        ax.annotate(
            "",
            xy=(x, y + 0.055),
            xytext=(x, y + 0.005),
            arrowprops={"arrowstyle": "->", "color": "#5e35b1", "linewidth": 1.0},
        )
    ax.text(0.10, 0.98, r"prescribed $w,\beta_x,\beta_y$", color="#5e35b1", fontsize=10)
    ax.text(0.13, 0.86, r"target constant $\boldsymbol{\kappa}$", color="#283593", fontsize=10)
    ax.text(0.33, 0.14, "no boundary solve", color="#455a64", fontsize=9)
    ax.set_title("Kirchhoff bending-field check: prescribed shell kinematics")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle=":", linewidth=0.45)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_sector_cantilever_setup(path: Path) -> None:
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        radial_divisions=3,
        angular_divisions=14,
        theta_start=0.0,
        theta_end=np.deg2rad(105.0),
    )
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    draw_mesh(ax, mesh, color="#7f7f7f", linewidth=0.42, alpha=0.8)
    start = mesh.node_sets["theta_start"]
    end = mesh.node_sets["theta_end"]
    inner = mesh.node_sets["inner"]
    outer = mesh.node_sets["outer"]
    ax.plot(mesh.nodes[start, 0], mesh.nodes[start, 1], color="#c62828", linewidth=3.0)
    ax.plot(mesh.nodes[end, 0], mesh.nodes[end, 1], color="#6a1b9a", linewidth=2.4)
    ax.plot(mesh.nodes[inner, 0], mesh.nodes[inner, 1], color="#546e7a", linewidth=1.3)
    ax.plot(mesh.nodes[outer, 0], mesh.nodes[outer, 1], color="#546e7a", linewidth=1.3)
    for node_id in end[:: max(1, len(end) // 4)]:
        x, y = mesh.nodes[int(node_id), :2]
        ax.annotate(
            "",
            xy=(x, y + 0.10),
            xytext=(x, y + 0.02),
            arrowprops={"arrowstyle": "->", "color": "#6a1b9a", "linewidth": 1.4},
        )
    ax.text(0.52, -0.04, "clamped radial edge", color="#c62828", fontsize=10)
    ax.text(-0.18, 0.96, "transverse line load", color="#6a1b9a", fontsize=10)
    ax.text(0.18, 0.43, "free circular edges", color="#455a64", fontsize=9)
    ax.set_title("sector cantilever shell-bending setup")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle=":", linewidth=0.45)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_field(mesh, displacement: np.ndarray, path: Path, title: str, annotations: str = "") -> None:
    w = np.asarray(displacement, dtype=float)[2:: mesh.dofs_per_node]
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    draw_mesh(ax, mesh, color="#a0a0a0", linewidth=0.32, alpha=0.65)
    scatter = ax.scatter(
        mesh.nodes[:, 0],
        mesh.nodes[:, 1],
        c=w,
        s=18,
        cmap="viridis",
        zorder=3,
    )
    if annotations == "cantilever":
        start = mesh.node_sets["theta_start"]
        end = mesh.node_sets["theta_end"]
        ax.plot(mesh.nodes[start, 0], mesh.nodes[start, 1], color="#c62828", linewidth=2.5)
        ax.plot(mesh.nodes[end, 0], mesh.nodes[end, 1], color="#6a1b9a", linewidth=2.0)
        ax.text(0.50, -0.04, "clamped radial edge", color="#c62828", fontsize=9)
        ax.text(-0.10, 1.0, "loaded radial edge", color="#6a1b9a", fontsize=9)
    elif annotations == "bending":
        ax.text(
            0.40,
            0.03,
            r"$\gamma_{xz},\gamma_{yz}\approx0$ target",
            color="#283593",
            fontsize=9,
        )
    ax.set_title(title)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle=":", linewidth=0.45)
    fig.colorbar(scatter, ax=ax, label="$w$")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_bending_field_convergence(
    rows: list[dict[str, float | int | str]],
    path: Path,
) -> None:
    dofs = [int(row["dof"]) for row in rows]
    curvature = [float(row["relative_curvature_error"]) for row in rows]
    shear = [float(row["normalized_shear_residual"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.0, 4.1))
    ax.loglog(dofs, curvature, marker="o", linewidth=2.0, label="curvature error")
    ax.loglog(dofs, shear, marker="s", linewidth=2.0, label="shear residual")
    ax.set_xlabel("degrees of freedom")
    ax.set_ylabel("normalized residual")
    ax.set_title("Kirchhoff bending field convergence")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_angle_sweep(rows: list[dict[str, float | int | str]], path: Path) -> None:
    angles = [float(row["angle_degrees"]) for row in rows]
    mean_w = [float(row["loaded_edge_mean_w"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(angles, mean_w, marker="o", linewidth=2.0, color="#1565c0")
    ax.set_xlabel("sector opening angle (degrees)")
    ax.set_ylabel("loaded-edge mean displacement")
    ax.grid(True, linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_reference_convergence(
    rows: list[dict[str, float | int | str]],
    path: Path,
    title: str,
) -> None:
    dofs = [int(row["dof"]) for row in rows]
    errors = [float(row["relative_error"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.loglog(dofs, errors, marker="o", linewidth=2.0, color="#2e7d32")
    ax.set_xlabel("degrees of freedom")
    ax.set_ylabel("relative error to refined reference")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_radial_band_pressure_setup(path: Path) -> None:
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        radial_divisions=4,
        angular_divisions=32,
        theta_start=0.0,
        theta_end=2.0 * np.pi,
    )
    pressure_function = radial_band_pressure_function()
    pressures = np.array([pressure_function(float(x), float(y)) for x, y in mesh.nodes[:, :2]])
    fig, ax = plt.subplots(figsize=(5.8, 5.1))
    draw_mesh(ax, mesh, color="#9e9e9e", linewidth=0.25, alpha=0.55)
    scatter = ax.scatter(
        mesh.nodes[:, 0],
        mesh.nodes[:, 1],
        c=pressures,
        s=20,
        cmap="magma",
        zorder=3,
    )
    inner = mesh.node_sets["inner"]
    outer = mesh.node_sets["outer"]
    ax.plot(mesh.nodes[inner, 0], mesh.nodes[inner, 1], color="#c62828", linewidth=2.6)
    ax.plot(mesh.nodes[outer, 0], mesh.nodes[outer, 1], color="#455a64", linewidth=1.8)
    ax.text(0.02, -0.05, "clamped inner edge", color="#c62828", fontsize=10)
    ax.text(-0.88, 0.07, "localized pressure band", color="#f57c00", fontsize=10)
    ax.text(0.45, 0.88, "free outer edge", color="#455a64", fontsize=9)
    ax.set_title("radial pressure-band plate setup")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle=":", linewidth=0.4)
    fig.colorbar(scatter, ax=ax, label="$p(R)$")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_radial_band_pressure(mesh, displacement, pressure_function, path: Path) -> None:
    w = np.asarray(displacement, dtype=float)[2:: mesh.dofs_per_node]
    pressures = np.array([pressure_function(float(x), float(y)) for x, y in mesh.nodes[:, :2]])
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), constrained_layout=True)
    for ax, values, title, label, cmap in [
        (axes[0], pressures, "radial pressure band", "$p(R)$", "magma"),
        (axes[1], w, "computed transverse displacement", "$w$", "viridis"),
    ]:
        draw_mesh(ax, mesh, color="#a0a0a0", linewidth=0.25, alpha=0.55)
        scatter = ax.scatter(
            mesh.nodes[:, 0],
            mesh.nodes[:, 1],
            c=values,
            s=15,
            cmap=cmap,
            zorder=3,
        )
        ax.set_title(title)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.set_aspect("equal", "box")
        ax.grid(True, linestyle=":", linewidth=0.4)
        fig.colorbar(scatter, ax=ax, label=label)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_harmonic_mode_resolution_setup(path: Path) -> None:
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.45,
        outer_radius=1.0,
        radial_divisions=3,
        angular_divisions=36,
        theta_start=0.0,
        theta_end=2.0 * np.pi,
    )
    mode = 6
    pressure = harmonic_pressure_function(mode, modulation=0.30)
    pressures = np.array([pressure(float(x), float(y)) for x, y in mesh.nodes[:, :2]])
    fig, ax = plt.subplots(figsize=(5.8, 5.1))
    draw_mesh(ax, mesh, color="#9e9e9e", linewidth=0.22, alpha=0.50)
    scatter = ax.scatter(
        mesh.nodes[:, 0],
        mesh.nodes[:, 1],
        c=pressures,
        s=18,
        cmap="coolwarm",
        zorder=3,
    )
    inner = mesh.node_sets["inner"]
    outer = mesh.node_sets["outer"]
    ax.plot(mesh.nodes[inner, 0], mesh.nodes[inner, 1], color="#c62828", linewidth=2.4)
    ax.plot(mesh.nodes[outer, 0], mesh.nodes[outer, 1], color="#455a64", linewidth=1.8)
    ax.text(0.02, -0.06, "clamped inner edge", color="#c62828", fontsize=10)
    ax.text(-0.94, 0.08, r"$p_m(\theta)=1+0.30\cos(m\theta)$", color="#283593", fontsize=10)
    ax.text(0.05, 0.88, "outer-edge Fourier response", color="#455a64", fontsize=9)
    ax.set_title("harmonic pressure plate setup")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle=":", linewidth=0.4)
    fig.colorbar(scatter, ax=ax, label=rf"$p_{{{mode}}}(\theta)$")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_mode_sweep(rows: list[dict[str, float | int | str]], path: Path) -> None:
    modes = [int(row["mode"]) for row in rows]
    errors = [float(row["relative_amplitude_error"]) for row in rows]
    coarse = [float(row["coarse_amplitude"]) for row in rows]
    reference = [float(row["reference_amplitude"]) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    axes[0].plot(modes, reference, marker="o", linewidth=2.0, label="reference")
    axes[0].plot(modes, coarse, marker="s", linewidth=2.0, label="coarse")
    axes[0].set_xlabel("pressure harmonic mode")
    axes[0].set_ylabel("outer displacement amplitude")
    axes[0].grid(True, linestyle=":", linewidth=0.6)
    axes[0].legend()

    axes[1].semilogy(modes, errors, marker="o", linewidth=2.0, color="#8a3ffc")
    axes[1].set_xlabel("pressure harmonic mode")
    axes[1].set_ylabel("relative amplitude error")
    axes[1].grid(True, which="both", linestyle=":", linewidth=0.6)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_table(
    rows: list[dict[str, float | int | str]],
    path: Path,
    first_column: str,
    keys: list[str],
) -> None:
    lines = [r"\begin{tabular}{l " + " ".join(["c"] * len(keys)) + "}", r"\hline"]
    labels = " & ".join([first_column] + [key.replace("_", r"\_") for key in keys])
    lines.append(labels + r" \\")
    lines.append(r"\hline")
    for row in rows:
        values = [str(row.get("case", "case"))]
        for key in keys:
            value = row[key]
            if isinstance(value, str):
                values.append(value)
            elif key.endswith("divisions") or key == "dof":
                values.append(str(int(value)))
            else:
                values.append(f"{float(value):.6e}")
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_angle_sweep_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{c r c c}",
        r"\hline",
        r"Angle & DOF & Mean loaded-edge $w$ & Max loaded-edge $w$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{float(row['angle_degrees']):.1f} & {int(row['dof'])} & "
            f"{float(row['loaded_edge_mean_w']):.6e} & "
            f"{float(row['loaded_edge_max_w']):.6e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_reference_convergence_table(
    rows: list[dict[str, float | int | str]],
    path: Path,
    quantity_label: str,
) -> None:
    lines = [
        r"\begin{tabular}{r r r c c}",
        r"\hline",
        rf"$n_R$ & $n_\theta$ & DOF & {quantity_label} & Relative error \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{int(row['radial_divisions'])} & {int(row['angular_divisions'])} & "
            f"{int(row['dof'])} & {float(row['quantity']):.6e} & "
            f"{float(row['relative_error']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_bending_field_convergence_table(
    rows: list[dict[str, float | int | str]],
    path: Path,
) -> None:
    lines = [
        r"\begin{tabular}{r r r c c c}",
        r"\hline",
        r"$n_R$ & $n_\theta$ & DOF & Curvature error & Shear residual & Membrane residual \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{int(row['radial_divisions'])} & {int(row['angular_divisions'])} & "
            f"{int(row['dof'])} & {float(row['relative_curvature_error']):.3e} & "
            f"{float(row['normalized_shear_residual']):.3e} & "
            f"{float(row['rms_membrane_strain']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_mode_sweep_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{r c c c}",
        r"\hline",
        r"Mode & Coarse amplitude & Reference amplitude & Relative error \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{int(row['mode'])} & {float(row['coarse_amplitude']):.6e} & "
            f"{float(row['reference_amplitude']):.6e} & "
            f"{float(row['relative_amplitude_error']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
