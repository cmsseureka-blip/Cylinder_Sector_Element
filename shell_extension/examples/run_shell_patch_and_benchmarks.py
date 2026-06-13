from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from plate_element import solve_dirichlet  # noqa: E402
from plate_element.solver import element_dofs  # noqa: E402
from shell_extension import (  # noqa: E402
    AnnularSectorTrigShellGeometry,
    MindlinShellMaterial,
    annular_sector_trig_shell_B_matrices,
    annular_sector_trig_shell_mesh,
    annular_sector_trig_shell_shape_functions,
    annular_sector_trig_shell_stiffness,
    annular_sector_trig_shell_strains,
    assemble_shell_stiffness,
    transverse_pressure_load,
    variable_transverse_pressure_load,
    assemble_q4_flat_shell_stiffness,
    q4_flat_shell_mesh,
    q4_flat_shell_stiffness,
    q4_transverse_pressure_load,
)


OUT_DIR = ROOT / "output" / "shell_extension"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_element_interpolation(OUT_DIR / "annular_trig_shell_element.png")
    plot_annular_plate_setup(OUT_DIR / "annular_plate_setup.png")

    diagnostics = run_basic_diagnostics()
    write_csv(diagnostics, OUT_DIR / "shell_basic_diagnostics.csv")
    write_diagnostics_table(diagnostics, OUT_DIR / "shell_basic_diagnostics_table.tex")

    benchmark = run_annular_plate_benchmark()
    write_csv(benchmark, OUT_DIR / "annular_plate_benchmark.csv")
    write_benchmark_table(benchmark, OUT_DIR / "annular_plate_benchmark_table.tex")
    plot_benchmark(benchmark, OUT_DIR / "annular_plate_benchmark.png")

    thickness = run_thickness_sensitivity()
    write_csv(thickness, OUT_DIR / "annular_plate_thickness_sensitivity.csv")
    write_thickness_table(thickness, OUT_DIR / "annular_plate_thickness_sensitivity_table.tex")
    plot_thickness_sensitivity(thickness, OUT_DIR / "annular_plate_thickness_sensitivity.png")

    shear_comparison = run_shear_treatment_comparison()
    write_csv(shear_comparison, OUT_DIR / "shear_treatment_comparison.csv")
    write_shear_comparison_table(shear_comparison, OUT_DIR / "shear_treatment_comparison_table.tex")
    plot_shear_comparison(shear_comparison, OUT_DIR / "shear_treatment_comparison.png")

    stabilization = run_stabilization_sensitivity()
    write_csv(stabilization, OUT_DIR / "stabilization_sensitivity.csv")
    write_stabilization_sensitivity_table(
        stabilization,
        OUT_DIR / "stabilization_sensitivity_table.tex",
    )
    plot_stabilization_sensitivity(
        stabilization,
        OUT_DIR / "stabilization_sensitivity.png",
    )

    ablation = run_trig_vs_q4_annular_ablation()
    write_csv(ablation, OUT_DIR / "trig_vs_q4_annular_ablation.csv")
    write_ablation_table(ablation, OUT_DIR / "trig_vs_q4_annular_ablation_table.tex")
    plot_ablation(ablation, OUT_DIR / "trig_vs_q4_annular_ablation.png")

    sector_resultants = run_sector_pressure_resultant_sweep()
    write_csv(sector_resultants, OUT_DIR / "sector_pressure_resultant_sweep.csv")
    write_sector_resultant_table(
        sector_resultants,
        OUT_DIR / "sector_pressure_resultant_sweep_table.tex",
    )
    plot_sector_resultant_sweep(
        sector_resultants,
        OUT_DIR / "sector_pressure_resultant_sweep.png",
    )

    quarter_full = run_quarter_full_annulus_comparison()
    write_csv(quarter_full, OUT_DIR / "quarter_full_annulus_comparison.csv")
    write_quarter_full_table(
        quarter_full,
        OUT_DIR / "quarter_full_annulus_comparison_table.tex",
    )
    plot_quarter_full_annulus_fields(OUT_DIR / "quarter_full_annulus_fields.png")

    harmonic = run_harmonic_pressure_response()
    write_csv(harmonic, OUT_DIR / "harmonic_pressure_response.csv")
    write_harmonic_response_table(harmonic, OUT_DIR / "harmonic_pressure_response_table.tex")
    plot_harmonic_response(harmonic, OUT_DIR / "harmonic_pressure_response.png")
    plot_harmonic_pressure_distribution(OUT_DIR / "harmonic_pressure_distribution.png")

    print("basic diagnostics")
    for row in diagnostics:
        print(f"{row['check']:<26} {row['value']:.3e}  {row['result']}")
    print()
    print("annular plate benchmark")
    for row in benchmark:
        print(
            f"nr={row['radial_divisions']:>2d} nt={row['angular_divisions']:>2d} "
            f"dof={row['dof']:>5d} w_outer={row['outer_w']:.6e} "
            f"rel={row['relative_error']:.3e}"
        )
    print()
    print("annular plate thickness sensitivity")
    for row in thickness:
        print(
            f"h={row['thickness']:.3f} w_outer={row['outer_w']:.6e} "
            f"ref={row['analytical_outer_w']:.6e} rel={row['relative_error']:.3e}"
        )
    print()
    print("shear treatment comparison")
    for row in shear_comparison:
        print(
            f"{row['shear_treatment']:<22} stab={row['shear_stabilization']:.3g} "
            f"w_outer={row['outer_w']:.6e} rel={row['relative_error']:.3e}"
        )
    print()
    print("stabilization sensitivity")
    for row in stabilization:
        print(
            f"eta={row['shear_stabilization']:.3g} "
            f"extra_modes={row['extra_zero_modes']} "
            f"w_outer={row['outer_w']:.6e} rel={row['relative_error']:.3e}"
        )
    print()
    print("trig vs Q4 annular ablation")
    for row in ablation:
        print(
            f"{row['element_family']:<8} nr={row['radial_divisions']:>2d} "
            f"nt={row['angular_divisions']:>2d} dof={row['dof']:>5d} "
            f"rel={row['relative_error']:.3e}"
        )
    print()
    print("sector pressure resultant sweep")
    for row in sector_resultants:
        print(
            f"angle={row['angle_degrees']:>6.1f} deg dof={row['dof']:>5d} "
            f"resultant={row['numerical_resultant']:.6e} rel={row['relative_error']:.3e}"
        )
    print()
    print("quarter/full annulus comparison")
    for row in quarter_full:
        print(
            f"{row['model']:<14} dof={row['dof']:>5d} "
            f"w_outer={row['outer_w']:.6e} rel={row['relative_error']:.3e}"
        )
    print()
    print("harmonic pressure response")
    for row in harmonic:
        print(
            f"nr={row['radial_divisions']:>2d} nt={row['angular_divisions']:>3d} "
            f"amp={row['outer_mode_amplitude']:.6e} "
            f"rel={row['relative_amplitude_error']:.3e}"
        )
    print(OUT_DIR)


def run_basic_diagnostics() -> list[dict[str, float | str]]:
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.7,
        outer_radius=1.6,
        radial_divisions=1,
        angular_divisions=1,
        theta_start=0.2,
        theta_end=1.3,
        center=(0.25, -0.4),
    )
    coords = mesh.nodes[mesh.elements[0]]
    center = np.asarray(mesh.metadata["center"], dtype=float)
    geometry = AnnularSectorTrigShellGeometry.from_nodes(center, coords)
    material = MindlinShellMaterial(young_modulus=1000.0, poisson_ratio=0.25, thickness=0.08)
    K = annular_sector_trig_shell_stiffness(geometry, coords, material)

    eigenvalues = np.linalg.eigvalsh(K)
    max_eig = float(np.max(np.abs(eigenvalues)))
    zero_count = int(np.count_nonzero(np.abs(eigenvalues) <= 1.0e-8 * max_eig))

    membrane_target = np.array([1.0e-3, -2.0e-4, 3.0e-4])
    curvature_target = np.array([2.0e-3, -1.0e-3, 4.0e-4])
    shear_target = np.array([5.0e-4, -3.0e-4])
    xy = coords[:, :2]
    x = xy[:, 0]
    y = xy[:, 1]

    membrane_u = np.zeros((6, 5), dtype=float)
    membrane_u[:, 0] = membrane_target[0] * x + 0.5 * membrane_target[2] * y
    membrane_u[:, 1] = membrane_target[1] * y + 0.5 * membrane_target[2] * x
    membrane = annular_sector_trig_shell_strains(
        0.37,
        0.61,
        geometry,
        coords,
        membrane_u.reshape(-1),
    )
    membrane_error = relative_norm(membrane.membrane - membrane_target, membrane_target)

    bending_u = np.zeros((6, 5), dtype=float)
    bending_u[:, 3] = curvature_target[0] * x + 0.5 * curvature_target[2] * y
    bending_u[:, 4] = curvature_target[1] * y + 0.5 * curvature_target[2] * x
    bending = annular_sector_trig_shell_strains(
        0.41,
        0.73,
        geometry,
        coords,
        bending_u.reshape(-1),
    )
    bending_error = relative_norm(bending.curvature - curvature_target, curvature_target)

    shear_u = np.zeros((6, 5), dtype=float)
    shear_u[:, 2] = shear_target[0] * x + shear_target[1] * y
    shear = annular_sector_trig_shell_strains(
        0.43,
        0.52,
        geometry,
        coords,
        shear_u.reshape(-1),
    )
    shear_error = relative_norm(shear.shear - shear_target, shear_target)

    rigid_modes = rigid_shell_modes(coords)
    rigid_energy = max(normalized_energy(K, mode) for mode in rigid_modes)

    symmetry_error = relative_norm(K - K.T, K)
    isotropy_error = isotropy_error_for_element(coords, geometry, material)
    pressure_error = pressure_resultant_error()

    return [
        row("zero energy modes", abs(zero_count - 6.0), "Passed" if zero_count == 6 else "Check"),
        row("membrane patch", membrane_error, pass_fail(membrane_error, 1.0e-11)),
        row("bending patch", bending_error, pass_fail(bending_error, 1.0e-11)),
        row("transverse shear patch", shear_error, pass_fail(shear_error, 1.0e-11)),
        row("rigid-body energy", rigid_energy, pass_fail(rigid_energy, 1.0e-11)),
        row("stiffness symmetry", symmetry_error, pass_fail(symmetry_error, 1.0e-13)),
        row("isotropy under rotation", isotropy_error, pass_fail(isotropy_error, 1.0e-11)),
        row("pressure resultant", pressure_error, pass_fail(pressure_error, 1.0e-11)),
    ]


def run_annular_plate_benchmark() -> list[dict[str, float | int | str]]:
    inner_radius = 0.5
    outer_radius = 1.0
    pressure = 1.0
    theta_start = 0.0
    theta_end = 0.5 * np.pi
    material = MindlinShellMaterial(
        young_modulus=1.0e6,
        poisson_ratio=0.3,
        thickness=0.02,
    )
    analytical = kirchhoff_clamped_free_annular_plate_w(
        outer_radius,
        inner_radius,
        outer_radius,
        pressure,
        material.young_modulus,
        material.poisson_ratio,
        material.thickness,
    )
    cases = [(1, 4), (2, 8), (3, 12), (4, 16), (6, 24), (8, 32)]
    rows: list[dict[str, float | int | str]] = []
    for radial_divisions, angular_divisions in cases:
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=theta_start,
            theta_end=theta_end,
        )
        K = assemble_shell_stiffness(mesh, material)
        loads = transverse_pressure_load(mesh, pressure=pressure, quadrature_order=4)
        prescribed = annular_plate_boundary_conditions(mesh)
        result = solve_dirichlet(K, loads, prescribed)
        w = result.displacement[2:: mesh.dofs_per_node]
        outer_w = float(np.mean(w[mesh.node_sets["outer"]]))
        rows.append(
            {
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "outer_w": outer_w,
                "analytical_outer_w": analytical,
                "relative_error": abs(outer_w - analytical) / max(abs(analytical), 1.0e-30),
            }
        )
    return rows


def run_thickness_sensitivity() -> list[dict[str, float | int | str]]:
    inner_radius = 0.5
    outer_radius = 1.0
    pressure = 1.0
    radial_divisions = 8
    angular_divisions = 32
    rows: list[dict[str, float | int | str]] = []
    for thickness in [0.20, 0.10, 0.05, 0.02]:
        material = MindlinShellMaterial(
            young_modulus=1.0e6,
            poisson_ratio=0.3,
            thickness=thickness,
        )
        analytical = kirchhoff_clamped_free_annular_plate_w(
            outer_radius,
            inner_radius,
            outer_radius,
            pressure,
            material.young_modulus,
            material.poisson_ratio,
            material.thickness,
        )
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        K = assemble_shell_stiffness(mesh, material)
        loads = transverse_pressure_load(mesh, pressure=pressure, quadrature_order=4)
        result = solve_dirichlet(K, loads, annular_plate_boundary_conditions(mesh))
        w = result.displacement[2:: mesh.dofs_per_node]
        outer_w = float(np.mean(w[mesh.node_sets["outer"]]))
        rows.append(
            {
                "thickness": thickness,
                "radius_ratio": thickness / outer_radius,
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "outer_w": outer_w,
                "analytical_outer_w": analytical,
                "relative_error": abs(outer_w - analytical) / max(abs(analytical), 1.0e-30),
            }
        )
    return rows


def run_shear_treatment_comparison() -> list[dict[str, float | int | str]]:
    inner_radius = 0.5
    outer_radius = 1.0
    pressure = 1.0
    radial_divisions = 8
    angular_divisions = 32
    material = MindlinShellMaterial(
        young_modulus=1.0e6,
        poisson_ratio=0.3,
        thickness=0.02,
    )
    analytical = kirchhoff_clamped_free_annular_plate_w(
        outer_radius,
        inner_radius,
        outer_radius,
        pressure,
        material.young_modulus,
        material.poisson_ratio,
        material.thickness,
    )
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        radial_divisions=radial_divisions,
        angular_divisions=angular_divisions,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    loads = transverse_pressure_load(mesh, pressure=pressure, quadrature_order=4)
    prescribed = annular_plate_boundary_conditions(mesh)
    rows: list[dict[str, float | int | str]] = []
    for treatment, stabilization in [
        ("full", 1.0),
        ("projected_stabilized", 0.005),
        ("mitc", 0.0),
    ]:
        K = assemble_shell_stiffness(
            mesh,
            material,
            shear_treatment=treatment,
            shear_stabilization=stabilization,
        )
        result = solve_dirichlet(K, loads, prescribed)
        w = result.displacement[2:: mesh.dofs_per_node]
        outer_w = float(np.mean(w[mesh.node_sets["outer"]]))
        rows.append(
            {
                "shear_treatment": treatment,
                "shear_stabilization": stabilization,
                "thickness": material.thickness,
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "outer_w": outer_w,
                "analytical_outer_w": analytical,
                "relative_error": abs(outer_w - analytical) / max(abs(analytical), 1.0e-30),
            }
        )
    return rows


def run_stabilization_sensitivity() -> list[dict[str, float | int | str]]:
    inner_radius = 0.5
    outer_radius = 1.0
    pressure = 1.0
    radial_divisions = 4
    angular_divisions = 16
    material = MindlinShellMaterial(
        young_modulus=1.0e6,
        poisson_ratio=0.3,
        thickness=0.02,
    )
    analytical = kirchhoff_clamped_free_annular_plate_w(
        outer_radius,
        inner_radius,
        outer_radius,
        pressure,
        material.young_modulus,
        material.poisson_ratio,
        material.thickness,
    )
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        radial_divisions=radial_divisions,
        angular_divisions=angular_divisions,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    loads = transverse_pressure_load(mesh, pressure=pressure, quadrature_order=4)
    prescribed = annular_plate_boundary_conditions(mesh)
    rows: list[dict[str, float | int | str]] = []
    for eta in [0.0, 0.001, 0.005, 0.01, 0.05, 0.10, 1.0]:
        K = assemble_shell_stiffness(
            mesh,
            material,
            shear_treatment="projected_stabilized",
            shear_stabilization=eta,
        )
        result = solve_dirichlet(K, loads, prescribed)
        w = result.displacement[2:: mesh.dofs_per_node]
        outer_w = float(np.mean(w[mesh.node_sets["outer"]]))
        zero_count = representative_element_zero_mode_count(mesh, material, eta)
        rows.append(
            {
                "shear_stabilization": eta,
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "outer_w": outer_w,
                "analytical_outer_w": analytical,
                "relative_error": abs(outer_w - analytical) / max(abs(analytical), 1.0e-30),
                "element_zero_modes": zero_count,
                "extra_zero_modes": max(0, zero_count - 6),
                "diagnosis": "hourglass risk" if zero_count > 6 else "stable",
            }
        )
    return rows


def representative_element_zero_mode_count(
    mesh,
    material: MindlinShellMaterial,
    shear_stabilization: float,
) -> int:
    center = np.asarray(mesh.metadata["center"], dtype=float)
    coords = mesh.nodes[mesh.elements[0]]
    geometry = AnnularSectorTrigShellGeometry.from_nodes(center, coords)
    K = annular_sector_trig_shell_stiffness(
        geometry,
        coords,
        material,
        shear_treatment="projected_stabilized",
        shear_stabilization=shear_stabilization,
    )
    eigenvalues = np.linalg.eigvalsh(K)
    threshold = 1.0e-8 * float(np.max(np.abs(eigenvalues)))
    return int(np.count_nonzero(np.abs(eigenvalues) <= threshold))


def run_trig_vs_q4_annular_ablation() -> list[dict[str, float | int | str]]:
    inner_radius = 0.5
    outer_radius = 1.0
    pressure = 1.0
    material = MindlinShellMaterial(
        young_modulus=1.0e6,
        poisson_ratio=0.3,
        thickness=0.02,
    )
    analytical = kirchhoff_clamped_free_annular_plate_w(
        outer_radius,
        inner_radius,
        outer_radius,
        pressure,
        material.young_modulus,
        material.poisson_ratio,
        material.thickness,
    )
    rows: list[dict[str, float | int | str]] = []
    for radial_divisions, angular_divisions in [(1, 4), (2, 8), (3, 12), (4, 16), (6, 24)]:
        trig_mesh = annular_sector_trig_shell_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        rows.append(
            solve_ablation_case(
                "trig6",
                trig_mesh,
                material,
                pressure,
                analytical,
                assemble_shell_stiffness,
                transverse_pressure_load,
            )
        )

        q4_mesh = q4_flat_shell_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=0.0,
            theta_end=0.5 * np.pi,
        )
        rows.append(
            solve_ablation_case(
                "straight Q4",
                q4_mesh,
                material,
                pressure,
                analytical,
                assemble_q4_flat_shell_stiffness,
                q4_transverse_pressure_load,
            )
        )
    return rows


def solve_ablation_case(
    element_family: str,
    mesh,
    material: MindlinShellMaterial,
    pressure: float,
    analytical: float,
    stiffness_assembler,
    load_builder,
) -> dict[str, float | int | str]:
    K = stiffness_assembler(mesh, material)
    loads = load_builder(mesh, pressure=pressure)
    result = solve_dirichlet(K, loads, annular_plate_boundary_conditions(mesh))
    w = result.displacement[2:: mesh.dofs_per_node]
    outer_w = float(np.mean(w[mesh.node_sets["outer"]]))
    return {
        "element_family": element_family,
        "radial_divisions": int(mesh.metadata.get("radial_divisions", 0))
        if "radial_divisions" in mesh.metadata
        else infer_radial_divisions(mesh),
        "angular_divisions": infer_angular_divisions(mesh),
        "dof": mesh.dofs_per_node * len(mesh.nodes),
        "outer_w": outer_w,
        "analytical_outer_w": analytical,
        "relative_error": abs(outer_w - analytical) / max(abs(analytical), 1.0e-30),
    }


def infer_radial_divisions(mesh) -> int:
    center = np.asarray(mesh.metadata["center"], dtype=float)
    radii = np.linalg.norm(mesh.nodes[:, :2] - center, axis=1)
    return len(np.unique(np.round(radii, decimals=12))) - 1


def infer_angular_divisions(mesh) -> int:
    if mesh.element_type.upper() == "ANNULAR_SECTOR_TRIG_SHELL":
        return len(mesh.elements) // max(infer_radial_divisions(mesh), 1)
    return len(mesh.elements) // max(infer_radial_divisions(mesh), 1)


def run_sector_pressure_resultant_sweep() -> list[dict[str, float | int | str]]:
    inner_radius = 0.5
    outer_radius = 1.0
    pressure = 2.75
    radial_divisions = 3
    rows: list[dict[str, float | int | str]] = []
    for angle_degrees in [10.0, 30.0, 60.0, 90.0, 180.0, 360.0]:
        angle = np.deg2rad(angle_degrees)
        angular_divisions = max(1, int(round(angle_degrees / 15.0)))
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=0.0,
            theta_end=angle,
        )
        loads = transverse_pressure_load(mesh, pressure=pressure, quadrature_order=5)
        numerical = float(np.sum(loads[2:: mesh.dofs_per_node]))
        exact_area = 0.5 * (outer_radius**2 - inner_radius**2) * angle
        exact = pressure * exact_area
        rows.append(
            {
                "angle_degrees": angle_degrees,
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "numerical_resultant": numerical,
                "exact_resultant": exact,
                "relative_error": abs(numerical - exact) / max(abs(exact), 1.0e-30),
            }
        )
    return rows


def run_quarter_full_annulus_comparison() -> list[dict[str, float | int | str]]:
    inner_radius = 0.5
    outer_radius = 1.0
    pressure = 1.0
    material = MindlinShellMaterial(
        young_modulus=1.0e6,
        poisson_ratio=0.3,
        thickness=0.02,
    )
    analytical = kirchhoff_clamped_free_annular_plate_w(
        outer_radius,
        inner_radius,
        outer_radius,
        pressure,
        material.young_modulus,
        material.poisson_ratio,
        material.thickness,
    )
    cases = [
        ("quarter symmetry", 0.5 * np.pi, 6, 24),
        ("full annulus", 2.0 * np.pi, 6, 96),
    ]
    rows: list[dict[str, float | int | str]] = []
    for label, angle, radial_divisions, angular_divisions in cases:
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=0.0,
            theta_end=angle,
        )
        K = assemble_shell_stiffness(mesh, material)
        loads = transverse_pressure_load(mesh, pressure=pressure, quadrature_order=4)
        prescribed = annular_plate_boundary_conditions(mesh)
        result = solve_dirichlet(K, loads, prescribed)
        w = result.displacement[2:: mesh.dofs_per_node]
        outer_w = float(np.mean(w[mesh.node_sets["outer"]]))
        rows.append(
            {
                "model": label,
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "outer_w": outer_w,
                "analytical_outer_w": analytical,
                "relative_error": abs(outer_w - analytical) / max(abs(analytical), 1.0e-30),
            }
        )
    if len(rows) == 2:
        difference = abs(float(rows[0]["outer_w"]) - float(rows[1]["outer_w"]))
        scale = max(abs(float(rows[1]["outer_w"])), 1.0e-30)
        rows[0]["quarter_full_difference"] = difference / scale
        rows[1]["quarter_full_difference"] = 0.0
    return rows


def run_harmonic_pressure_response() -> list[dict[str, float | int | str]]:
    inner_radius = 0.5
    outer_radius = 1.0
    material = MindlinShellMaterial(
        young_modulus=1.0e6,
        poisson_ratio=0.3,
        thickness=0.035,
    )
    mode = 3
    modulation = 0.35
    pressure_scale = 1.0

    def pressure(x: float, y: float) -> float:
        theta = np.arctan2(y, x)
        return pressure_scale * (1.0 + modulation * np.cos(mode * theta))

    reference_mesh = annular_sector_trig_shell_mesh(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        radial_divisions=8,
        angular_divisions=72,
        theta_start=0.0,
        theta_end=2.0 * np.pi,
    )
    reference = solve_annular_model(reference_mesh, material, pressure)
    reference_amp = outer_fourier_amplitude(reference_mesh, reference, mode)
    reference_mean = outer_mean_displacement(reference_mesh, reference)

    rows: list[dict[str, float | int | str]] = []
    for radial_divisions, angular_divisions in [(2, 12), (3, 18), (4, 24), (6, 36), (8, 48)]:
        mesh = annular_sector_trig_shell_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            radial_divisions=radial_divisions,
            angular_divisions=angular_divisions,
            theta_start=0.0,
            theta_end=2.0 * np.pi,
        )
        displacement = solve_annular_model(mesh, material, pressure)
        mean_w = outer_mean_displacement(mesh, displacement)
        amplitude = outer_fourier_amplitude(mesh, displacement, mode)
        rows.append(
            {
                "radial_divisions": radial_divisions,
                "angular_divisions": angular_divisions,
                "dof": mesh.dofs_per_node * len(mesh.nodes),
                "pressure_mode": mode,
                "pressure_modulation": modulation,
                "outer_mean_w": mean_w,
                "reference_outer_mean_w": reference_mean,
                "outer_mode_amplitude": amplitude,
                "reference_outer_mode_amplitude": reference_amp,
                "relative_amplitude_error": abs(amplitude - reference_amp)
                / max(abs(reference_amp), 1.0e-30),
            }
        )
    return rows


def solve_annular_model(mesh, material: MindlinShellMaterial, pressure_function) -> np.ndarray:
    K = assemble_shell_stiffness(mesh, material)
    loads = variable_transverse_pressure_load(mesh, pressure_function, quadrature_order=4)
    result = solve_dirichlet(K, loads, annular_plate_boundary_conditions(mesh))
    return result.displacement


def outer_mean_displacement(mesh, displacement: np.ndarray) -> float:
    w = np.asarray(displacement, dtype=float)[2:: mesh.dofs_per_node]
    return float(np.mean(w[mesh.node_sets["outer"]]))


def outer_fourier_amplitude(mesh, displacement: np.ndarray, mode: int) -> float:
    outer = np.asarray(mesh.node_sets["outer"], dtype=int)
    coords = mesh.nodes[outer]
    theta = np.arctan2(coords[:, 1], coords[:, 0])
    w = np.asarray(displacement, dtype=float)[2:: mesh.dofs_per_node][outer]
    cos_coeff = 2.0 * float(np.mean(w * np.cos(mode * theta)))
    sin_coeff = 2.0 * float(np.mean(w * np.sin(mode * theta)))
    return float(np.hypot(cos_coeff, sin_coeff))


def annular_plate_boundary_conditions(mesh) -> dict[int, float]:
    prescribed: dict[int, float] = {}
    dof = mesh.dofs_per_node
    for node_id in mesh.node_sets["inner"]:
        base = dof * int(node_id)
        for offset in range(dof):
            prescribed[base + offset] = 0.0

    if "theta_start" in mesh.node_sets:
        for node_id in mesh.node_sets["theta_start"]:
            base = dof * int(node_id)
            prescribed.setdefault(base + 1, 0.0)
            prescribed.setdefault(base + 4, 0.0)
    if "theta_end" in mesh.node_sets:
        for node_id in mesh.node_sets["theta_end"]:
            base = dof * int(node_id)
            prescribed.setdefault(base + 0, 0.0)
            prescribed.setdefault(base + 3, 0.0)
    return prescribed


def kirchhoff_clamped_free_annular_plate_w(
    radius: float,
    inner_radius: float,
    outer_radius: float,
    pressure: float,
    young_modulus: float,
    poisson_ratio: float,
    thickness: float,
) -> float:
    flexural_rigidity = young_modulus * thickness**3 / (12.0 * (1.0 - poisson_ratio**2))
    q_over_d = pressure / flexural_rigidity
    a = inner_radius
    b = outer_radius
    nu = poisson_ratio

    def terms(r: float) -> tuple[float, float, float, float, float]:
        log_r = np.log(r)
        particular = q_over_d * r**4 / 64.0
        return particular, r**2 * log_r, r**2, log_r, 1.0

    def slope_terms(r: float) -> tuple[float, float, float, float, float]:
        particular = q_over_d * r**3 / 16.0
        return particular, 2.0 * r * np.log(r) + r, 2.0 * r, 1.0 / r, 0.0

    def moment_terms(r: float) -> tuple[float, float, float, float, float]:
        particular = q_over_d * r**2 * (3.0 + nu) / 16.0
        a_term = 2.0 * (1.0 + nu) * np.log(r) + 3.0 + nu
        b_term = 2.0 * (1.0 + nu)
        c_term = -(1.0 - nu) / r**2
        return particular, a_term, b_term, c_term, 0.0

    def shear_terms(r: float) -> tuple[float, float, float, float, float]:
        particular = q_over_d * r / 2.0
        return particular, 4.0 / r, 0.0, 0.0, 0.0

    equations = [
        terms(a),
        slope_terms(a),
        moment_terms(b),
        shear_terms(b),
    ]
    matrix = np.array([eq[1:] for eq in equations], dtype=float)
    rhs = -np.array([eq[0] for eq in equations], dtype=float)
    constants = np.linalg.solve(matrix, rhs)
    all_terms = terms(radius)
    return float(all_terms[0] + np.dot(np.asarray(all_terms[1:]), constants))


def rigid_shell_modes(coords: np.ndarray) -> list[np.ndarray]:
    xy = coords[:, :2]
    x = xy[:, 0]
    y = xy[:, 1]
    modes = []

    tx = np.zeros((6, 5), dtype=float)
    tx[:, 0] = 1.0
    modes.append(tx.reshape(-1))

    ty = np.zeros((6, 5), dtype=float)
    ty[:, 1] = 1.0
    modes.append(ty.reshape(-1))

    tz = np.zeros((6, 5), dtype=float)
    tz[:, 2] = 1.0
    modes.append(tz.reshape(-1))

    rz = np.zeros((6, 5), dtype=float)
    rz[:, 0] = -y
    rz[:, 1] = x
    modes.append(rz.reshape(-1))

    rx = np.zeros((6, 5), dtype=float)
    rx[:, 2] = y
    rx[:, 4] = -1.0
    modes.append(rx.reshape(-1))

    ry = np.zeros((6, 5), dtype=float)
    ry[:, 2] = -x
    ry[:, 3] = 1.0
    modes.append(ry.reshape(-1))
    return modes


def normalized_energy(K: np.ndarray, vector: np.ndarray) -> float:
    scale = float(np.max(np.abs(np.linalg.eigvalsh(K))) * (vector @ vector))
    if scale <= 0.0:
        return 0.0
    return abs(float(vector @ (K @ vector))) / scale


def isotropy_error_for_element(
    coords: np.ndarray,
    geometry: AnnularSectorTrigShellGeometry,
    material: MindlinShellMaterial,
) -> float:
    K = annular_sector_trig_shell_stiffness(geometry, coords, material)
    angle = 0.37
    c = np.cos(angle)
    s = np.sin(angle)
    R = np.array([[c, -s], [s, c]], dtype=float)
    center = np.asarray(geometry.center, dtype=float)
    rotated_xy = (coords[:, :2] - center) @ R.T + center
    rotated_geometry = AnnularSectorTrigShellGeometry.from_nodes(center, rotated_xy)
    K_rot = annular_sector_trig_shell_stiffness(rotated_geometry, rotated_xy, material)

    T = np.zeros((30, 30), dtype=float)
    block = np.array(
        [
            [c, -s, 0.0, 0.0, 0.0],
            [s, c, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c, -s],
            [0.0, 0.0, 0.0, s, c],
        ],
        dtype=float,
    )
    for node in range(6):
        sl = slice(5 * node, 5 * node + 5)
        T[sl, sl] = block
    return relative_norm(K_rot - T @ K @ T.T, K_rot)


def pressure_resultant_error() -> float:
    pressure = 7.0
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.8,
        outer_radius=1.4,
        radial_divisions=2,
        angular_divisions=3,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    loads = transverse_pressure_load(mesh, pressure=pressure, quadrature_order=5)
    total = float(np.sum(loads[2:: mesh.dofs_per_node]))
    exact_area = 0.5 * (1.4**2 - 0.8**2) * 0.5 * np.pi
    exact = pressure * exact_area
    return abs(total - exact) / exact


def relative_norm(value: np.ndarray, reference: np.ndarray) -> float:
    numerator = float(np.linalg.norm(np.asarray(value, dtype=float)))
    denominator = float(np.linalg.norm(np.asarray(reference, dtype=float)))
    return numerator / max(denominator, 1.0)


def row(check: str, value: float, result: str) -> dict[str, float | str]:
    return {"check": check, "value": float(value), "result": result}


def pass_fail(value: float, tolerance: float) -> str:
    return "Passed" if value <= tolerance else "Check"


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_diagnostics_table(rows: list[dict[str, float | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l c c}",
        r"\hline",
        r"Check & Error or residual & Result \\",
        r"\hline",
    ]
    for item in rows:
        lines.append(
            f"{item['check']} & {float(item['value']):.3e} & {item['result']} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_benchmark_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{r r r c c}",
        r"\hline",
        r"$n_R$ & $n_\theta$ & DOF & $w_o^h$ & $e_w$ \\",
        r"\hline",
    ]
    for item in rows:
        lines.append(
            f"{int(item['radial_divisions'])} & {int(item['angular_divisions'])} & "
            f"{int(item['dof'])} & {float(item['outer_w']):.6e} & "
            f"{float(item['relative_error']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_thickness_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{c c c c}",
        r"\hline",
        r"$h$ & $h/R_o$ & $w_o^h$ & $e_w$ \\",
        r"\hline",
    ]
    for item in rows:
        lines.append(
            f"{float(item['thickness']):.3f} & {float(item['radius_ratio']):.3f} & "
            f"{float(item['outer_w']):.6e} & {float(item['relative_error']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_shear_comparison_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l c c c}",
        r"\hline",
        r"Shear treatment & Stabilization & $w_o^h$ & $e_w$ \\",
        r"\hline",
    ]
    for item in rows:
        treatment = str(item["shear_treatment"]).replace("_", r"\_")
        stabilization = (
            "--" if str(item["shear_treatment"]) == "mitc" else f"{float(item['shear_stabilization']):.3g}"
        )
        lines.append(
            f"{treatment} & {stabilization} & "
            f"{float(item['outer_w']):.6e} & {float(item['relative_error']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_stabilization_sensitivity_table(
    rows: list[dict[str, float | int | str]],
    path: Path,
) -> None:
    lines = [
        r"\begin{tabular}{c c c c c}",
        r"\hline",
        r"$\eta$ & $w_o^h$ & $e_w$ & Zero modes & Diagnosis \\",
        r"\hline",
    ]
    for item in rows:
        lines.append(
            f"{float(item['shear_stabilization']):.3g} & "
            f"{float(item['outer_w']):.6e} & "
            f"{float(item['relative_error']):.3e} & "
            f"{int(item['element_zero_modes'])} & "
            f"{item['diagnosis']} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_ablation_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    grouped: dict[tuple[int, int], dict[str, dict[str, float | int | str]]] = {}
    for item in rows:
        key = (int(item["radial_divisions"]), int(item["angular_divisions"]))
        grouped.setdefault(key, {})[str(item["element_family"])] = item

    lines = [
        r"\begin{tabular}{r r r c r c}",
        r"\hline",
        r"$n_R$ & $n_\theta$ & Trig DOF & Trig $e_w$ & Q4 DOF & Q4 $e_w$ \\",
        r"\hline",
    ]
    for key in sorted(grouped):
        trig = grouped[key]["trig6"]
        q4 = grouped[key]["straight Q4"]
        lines.append(
            f"{key[0]} & {key[1]} & {int(trig['dof'])} & "
            f"{float(trig['relative_error']):.3e} & {int(q4['dof'])} & "
            f"{float(q4['relative_error']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_sector_resultant_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{c r r c}",
        r"\hline",
        r"Angle & $n_\theta$ & DOF & Resultant error \\",
        r"\hline",
    ]
    for item in rows:
        lines.append(
            f"{float(item['angle_degrees']):.1f} & {int(item['angular_divisions'])} & "
            f"{int(item['dof'])} & {float(item['relative_error']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_quarter_full_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l r c c c}",
        r"\hline",
        r"Model & DOF & $w_o^h$ & $e_w$ & Quarter/full gap \\",
        r"\hline",
    ]
    for item in rows:
        lines.append(
            f"{item['model']} & {int(item['dof'])} & {float(item['outer_w']):.6e} & "
            f"{float(item['relative_error']):.3e} & "
            f"{float(item.get('quarter_full_difference', 0.0)):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_harmonic_response_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{r r r c c}",
        r"\hline",
        r"$n_R$ & $n_\theta$ & DOF & Outer mode amplitude & Relative error \\",
        r"\hline",
    ]
    for item in rows:
        lines.append(
            f"{int(item['radial_divisions'])} & {int(item['angular_divisions'])} & "
            f"{int(item['dof'])} & {float(item['outer_mode_amplitude']):.6e} & "
            f"{float(item['relative_amplitude_error']):.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_element_interpolation(path: Path) -> None:
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.7,
        outer_radius=1.5,
        radial_divisions=1,
        angular_divisions=1,
        theta_start=np.deg2rad(18.0),
        theta_end=np.deg2rad(86.0),
    )
    coords = mesh.nodes[mesh.elements[0]]
    center = np.asarray(mesh.metadata["center"], dtype=float)
    geometry = AnnularSectorTrigShellGeometry.from_nodes(center, coords)

    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    draw_element_boundary(ax, coords, geometry, color="#1f77b4", linewidth=2.0)
    ax.scatter(coords[:, 0], coords[:, 1], s=42, color="#d62728", zorder=4)
    for node_id, point in enumerate(coords, start=1):
        ax.text(point[0] + 0.025, point[1] + 0.025, str(node_id), fontsize=9)
    ax.scatter([0.0], [0.0], s=24, color="black")
    ax.set_title("six-node trigonometric annular sector shell")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle=":", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_annular_plate_setup(path: Path) -> None:
    mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.5,
        outer_radius=1.0,
        radial_divisions=2,
        angular_divisions=8,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    draw_mesh(ax, mesh, color="#767676", linewidth=0.45, alpha=0.85)
    ax.scatter(
        mesh.nodes[mesh.node_sets["inner"], 0],
        mesh.nodes[mesh.node_sets["inner"], 1],
        s=18,
        color="#c62828",
        label="clamped inner edge",
        zorder=4,
    )
    for name, color in [("theta_start", "#1565c0"), ("theta_end", "#1565c0")]:
        ids = mesh.node_sets[name]
        ax.plot(mesh.nodes[ids, 0], mesh.nodes[ids, 1], color=color, linewidth=2.0)
    arrow_points = [
        (0.72, 0.18),
        (0.82, 0.42),
        (0.58, 0.58),
        (0.30, 0.78),
    ]
    for x, y in arrow_points:
        ax.annotate(
            "",
            xy=(x, y),
            xytext=(x - 0.06, y + 0.08),
            arrowprops={"arrowstyle": "->", "color": "#6a1b9a", "linewidth": 1.4},
        )
    ax.text(0.58, 0.92, "transverse pressure", color="#6a1b9a", fontsize=10)
    ax.text(0.42, 0.14, "clamped", color="#c62828", fontsize=10)
    ax.text(0.91, 0.04, "sym.", color="#1565c0", fontsize=10)
    ax.text(0.04, 0.93, "sym.", color="#1565c0", fontsize=10)
    ax.set_title("quarter annular plate benchmark setup")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal", "box")
    ax.grid(True, linestyle=":", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_thickness_sensitivity(rows: list[dict[str, float | int | str]], path: Path) -> None:
    ratios = [float(row["radius_ratio"]) for row in rows]
    errors = [float(row["relative_error"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.semilogx(ratios, errors, marker="o", linewidth=2.0, color="#00897b")
    ax.invert_xaxis()
    ax.set_xlabel("$h/R_o$")
    ax.set_ylabel("relative outer-deflection error")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_shear_comparison(rows: list[dict[str, float | int | str]], path: Path) -> None:
    labels = [str(row["shear_treatment"]).replace("_", "\n") for row in rows]
    errors = [float(row["relative_error"]) for row in rows]
    colors = ["#b71c1c", "#2e7d32", "#1565c0"][: len(rows)]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    bars = ax.bar(labels, errors, color=colors, width=0.62)
    ax.set_ylabel("relative outer-deflection error")
    ax.set_yscale("log")
    ax.grid(True, axis="y", which="both", linestyle=":", linewidth=0.6)
    for bar, value in zip(bars, errors):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value * 1.15,
            f"{value:.2e}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_stabilization_sensitivity(
    rows: list[dict[str, float | int | str]],
    path: Path,
) -> None:
    etas = [float(row["shear_stabilization"]) for row in rows]
    errors = [float(row["relative_error"]) for row in rows]
    extra_modes = [int(row["extra_zero_modes"]) for row in rows]
    x = [eta if eta > 0.0 else 2.0e-4 for eta in etas]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), constrained_layout=True)
    axes[0].semilogx(x, errors, marker="o", linewidth=2.0, color="#2e7d32")
    axes[0].axvline(0.005, color="#555555", linestyle="--", linewidth=1.0)
    axes[0].text(0.0055, max(errors) * 0.55, "default", fontsize=9)
    axes[0].set_xlabel("shear stabilization $\\eta$")
    axes[0].set_ylabel("relative outer-deflection error")
    axes[0].grid(True, which="both", linestyle=":", linewidth=0.6)
    axes[0].set_xticks([2.0e-4, 1.0e-3, 5.0e-3, 1.0e-2, 5.0e-2, 1.0e-1, 1.0])
    axes[0].set_xticklabels(["0", "0.001", "0.005", "0.01", "0.05", "0.1", "1"])

    axes[1].semilogx(x, extra_modes, marker="s", linewidth=2.0, color="#b71c1c")
    axes[1].set_xlabel("shear stabilization $\\eta$")
    axes[1].set_ylabel("extra element zero modes")
    axes[1].grid(True, which="both", linestyle=":", linewidth=0.6)
    axes[1].set_xticks([2.0e-4, 1.0e-3, 5.0e-3, 1.0e-2, 5.0e-2, 1.0e-1, 1.0])
    axes[1].set_xticklabels(["0", "0.001", "0.005", "0.01", "0.05", "0.1", "1"])
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_ablation(rows: list[dict[str, float | int | str]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    styles = {
        "trig6": {"marker": "o", "color": "#1565c0", "label": "trig6 annular shell"},
        "straight Q4": {"marker": "s", "color": "#ef6c00", "label": "straight Q4 shell"},
    }
    for family, style in styles.items():
        family_rows = [row for row in rows if row["element_family"] == family]
        dofs = [int(row["dof"]) for row in family_rows]
        errors = [float(row["relative_error"]) for row in family_rows]
        ax.loglog(dofs, errors, linewidth=2.0, **style)
    ax.set_xlabel("degrees of freedom")
    ax.set_ylabel("relative outer-deflection error")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_sector_resultant_sweep(
    rows: list[dict[str, float | int | str]],
    path: Path,
) -> None:
    angles = [float(row["angle_degrees"]) for row in rows]
    errors = [max(float(row["relative_error"]), 1.0e-18) for row in rows]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.semilogy(angles, errors, marker="o", linewidth=2.0, color="#3949ab")
    ax.set_xlabel("sector angle (degrees)")
    ax.set_ylabel("relative pressure-resultant error")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_quarter_full_annulus_fields(path: Path) -> None:
    material = MindlinShellMaterial(
        young_modulus=1.0e6,
        poisson_ratio=0.3,
        thickness=0.02,
    )
    quarter_mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.5,
        outer_radius=1.0,
        radial_divisions=4,
        angular_divisions=16,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    full_mesh = annular_sector_trig_shell_mesh(
        inner_radius=0.5,
        outer_radius=1.0,
        radial_divisions=4,
        angular_divisions=64,
        theta_start=0.0,
        theta_end=2.0 * np.pi,
    )
    pressure = lambda _x, _y: 1.0
    quarter_u = solve_annular_model(quarter_mesh, material, pressure)
    full_u = solve_annular_model(full_mesh, material, pressure)
    quarter_w = quarter_u[2:: quarter_mesh.dofs_per_node]
    full_w = full_u[2:: full_mesh.dofs_per_node]
    vmin = min(float(np.min(quarter_w)), float(np.min(full_w)))
    vmax = max(float(np.max(quarter_w)), float(np.max(full_w)))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), constrained_layout=True)
    scatter = None
    for ax, mesh, w, title in [
        (axes[0], quarter_mesh, quarter_w, "quarter symmetry"),
        (axes[1], full_mesh, full_w, "full annulus"),
    ]:
        draw_mesh(ax, mesh, color="#a8a8a8", linewidth=0.25, alpha=0.6)
        scatter = ax.scatter(
            mesh.nodes[:, 0],
            mesh.nodes[:, 1],
            c=w,
            s=16,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            zorder=3,
        )
        ax.set_title(title)
        ax.set_aspect("equal", "box")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.grid(True, linestyle=":", linewidth=0.4)
    if scatter is not None:
        fig.colorbar(scatter, ax=axes, label="$w$")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_harmonic_pressure_distribution(path: Path) -> None:
    inner_radius = 0.5
    outer_radius = 1.0
    mode = 3
    modulation = 0.35
    theta_edges = np.linspace(0.0, 2.0 * np.pi, 241)
    radius_edges = np.linspace(inner_radius, outer_radius, 41)
    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    radius_centers = 0.5 * (radius_edges[:-1] + radius_edges[1:])
    theta_grid, _ = np.meshgrid(theta_centers, radius_centers)
    pressure = 1.0 + modulation * np.cos(mode * theta_grid)

    fig, ax = plt.subplots(figsize=(5.4, 5.0), subplot_kw={"projection": "polar"})
    image = ax.pcolormesh(theta_edges, radius_edges, pressure, shading="auto", cmap="coolwarm")
    ax.set_rlim(0.0, outer_radius)
    ax.set_rticks([inner_radius, outer_radius])
    ax.set_yticklabels(["$R_i$", "$R_o$"])
    ax.set_title("harmonic full-annulus pressure")
    ax.grid(True, linestyle=":", linewidth=0.5)
    fig.colorbar(image, ax=ax, label="$p(\\theta)/p_0$")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_benchmark(rows: list[dict[str, float | int | str]], path: Path) -> None:
    dofs = [int(row["dof"]) for row in rows]
    errors = [float(row["relative_error"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.loglog(dofs, errors, marker="o", linewidth=2.0)
    ax.set_xlabel("degrees of freedom")
    ax.set_ylabel("relative outer-deflection error")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_harmonic_response(rows: list[dict[str, float | int | str]], path: Path) -> None:
    dofs = [int(row["dof"]) for row in rows]
    errors = [float(row["relative_amplitude_error"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.loglog(dofs, errors, marker="s", linewidth=2.0, color="#8a3ffc")
    ax.set_xlabel("degrees of freedom")
    ax.set_ylabel("relative harmonic-amplitude error")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_mesh(
    ax,
    mesh,
    color: str = "#777777",
    linewidth: float = 0.5,
    alpha: float = 1.0,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigShellGeometry.from_nodes(center, coords)
        draw_element_boundary(
            ax,
            coords,
            geometry,
            color=color,
            linewidth=linewidth,
            alpha=alpha,
        )


def draw_element_boundary(
    ax,
    coords: np.ndarray,
    geometry: AnnularSectorTrigShellGeometry,
    color: str,
    linewidth: float,
    alpha: float = 1.0,
) -> None:
    samples = np.linspace(0.0, 1.0, 25)
    boundaries = [
        [(0.0, s) for s in samples],
        [(1.0, s) for s in samples],
        [(r, 0.0) for r in samples],
        [(r, 1.0) for r in samples],
    ]
    for boundary in boundaries:
        points = np.array(
            [element_physical_point(coords, geometry, r, s) for r, s in boundary],
            dtype=float,
        )
        ax.plot(
            points[:, 0],
            points[:, 1],
            color=color,
            linewidth=linewidth,
            alpha=alpha,
        )


def element_physical_point(
    coords: np.ndarray,
    geometry: AnnularSectorTrigShellGeometry,
    r: float,
    s: float,
) -> np.ndarray:
    N = annular_sector_trig_shell_shape_functions(r, s, geometry.angle).reshape(6)
    return N @ coords[:, :2]


if __name__ == "__main__":
    main()
