from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorSolidGeometry,
    AnnularSectorTrig18SolidGeometry,
    AnnularSectorTrigSolidGeometry,
    Mesh,
    SolidMaterial,
    annular_sector_solid_mesh,
    annular_sector_solid_physical_coordinates,
    annular_sector_solid_shape_functions,
    annular_sector_trig18_solid_mesh,
    annular_sector_trig18_solid_shape_functions,
    annular_sector_trig_solid_mesh,
    annular_sector_trig_solid_shape_functions,
    assemble_stiffness,
    element_results,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
    h20_shape_functions,
    solve_dirichlet,
)
from plate_element.hexahedron import h20_shape_derivatives  # noqa: E402

OUT = ROOT / "output" / "cylindrical_sector_additional_benchmarks"


@dataclass(frozen=True)
class BenchmarkSolution:
    name: str
    mesh: Mesh
    displacement: np.ndarray
    stress: np.ndarray
    von_mises: np.ndarray
    centers: np.ndarray
    energy: float
    loads: np.ndarray

    @property
    def dof(self) -> int:
        return int(self.mesh.dofs_per_node * len(self.mesh.nodes))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    partial_rows, partial_reference = run_partial_pressure_benchmark(material)
    finite_rows, finite_reference = run_finite_length_benchmark(material)
    write_reference_stability_table([partial_reference, finite_reference])
    print_summary(partial_rows, finite_rows)


def run_partial_pressure_benchmark(material: SolidMaterial) -> tuple[list[dict], dict]:
    params = {
        "inner_radius": 0.5,
        "outer_radius": 1.0,
        "height": 0.25,
        "radial_divisions": 4,
        "axial_divisions": 2,
        "theta_start": 0.0,
        "theta_end": 2.0 * np.pi,
    }
    pressure_peak = 5.0e6
    theta_center = 0.5 * np.pi
    half_width = np.pi / 8.0
    pressure_fn = smooth_double_pressure_patch(pressure_peak, theta_center, half_width)

    reference = solve_case(
        "H20",
        h20_annular_sector_solid_mesh(**params, angular_divisions=64),
        material,
        variable_inner_cylindrical_pressure_load,
        pressure_fn,
        full_cylinder_minimal_constraints,
    )
    stability = solve_case(
        "H20 stability",
        h20_annular_sector_solid_mesh(**params, angular_divisions=48),
        material,
        variable_inner_cylindrical_pressure_load,
        pressure_fn,
        full_cylinder_minimal_constraints,
    )
    reference_info = {
        "benchmark": "non-axisymmetric pressure patch",
        "reference_element": "H20",
        "reference_angular_divisions": 64,
        "reference_dof": reference.dof,
        "reference_energy": reference.energy,
        "stability_angular_divisions": 48,
        "stability_dof": stability.dof,
        "stability_energy": stability.energy,
        "stability_energy_difference": relative_scalar_error(stability.energy, reference.energy),
    }

    rows = []
    selected_solutions: dict[str, BenchmarkSolution] = {}
    monitors = partial_pressure_monitors(params, theta_center)
    for angular_divisions in (8, 16, 32, 64):
        for element_name, factory in element_factories():
            if element_name == "H20" and angular_divisions == 64:
                solution = reference
            else:
                solution = solve_case(
                    element_name,
                    factory(**params, angular_divisions=angular_divisions),
                    material,
                    variable_inner_cylindrical_pressure_load,
                    pressure_fn,
                    full_cylinder_minimal_constraints,
                )
            if angular_divisions == 32:
                selected_solutions[element_name] = solution
            rows.append(
                partial_pressure_row(
                    solution,
                    reference,
                    reference_info,
                    angular_divisions,
                    monitors,
                    params,
                    theta_center,
                    half_width,
                )
            )

    write_csv(OUT / "partial_pressure_benchmark_results.csv", rows)
    write_partial_pressure_table(rows)
    save_partial_pressure_mesh_bc_load(params, pressure_fn, theta_center, half_width)
    save_partial_pressure_distribution(pressure_fn)
    save_partial_pressure_error_plot(rows)
    save_partial_pressure_displacement_contour(selected_solutions, params)
    save_partial_pressure_stress_contour(selected_solutions, params)
    return rows, reference_info


def run_finite_length_benchmark(material: SolidMaterial) -> tuple[list[dict], dict]:
    params = {
        "inner_radius": 0.5,
        "outer_radius": 1.0,
        "height": 1.0,
        "radial_divisions": 4,
        "axial_divisions": 4,
        "theta_start": 0.0,
        "theta_end": 0.5 * np.pi,
    }
    pressure = 5.0e6
    pressure_fn = lambda theta, z: pressure

    reference = solve_case(
        "H20",
        h20_annular_sector_solid_mesh(**params, angular_divisions=32),
        material,
        variable_inner_cylindrical_pressure_load,
        pressure_fn,
        quarter_open_ended_constraints,
    )
    stability = solve_case(
        "H20 stability",
        h20_annular_sector_solid_mesh(**params, angular_divisions=24),
        material,
        variable_inner_cylindrical_pressure_load,
        pressure_fn,
        quarter_open_ended_constraints,
    )
    reference_info = {
        "benchmark": "finite-length end effects",
        "reference_element": "H20",
        "reference_angular_divisions": 32,
        "reference_dof": reference.dof,
        "reference_energy": reference.energy,
        "stability_angular_divisions": 24,
        "stability_dof": stability.dof,
        "stability_energy": stability.energy,
        "stability_energy_difference": relative_scalar_error(stability.energy, reference.energy),
    }

    rows = []
    selected_solutions: dict[str, BenchmarkSolution] = {}
    monitors = finite_length_monitors(params)
    for angular_divisions in (4, 8, 16, 32):
        for element_name, factory in element_factories():
            if element_name == "H20" and angular_divisions == 32:
                solution = reference
            else:
                solution = solve_case(
                    element_name,
                    factory(**params, angular_divisions=angular_divisions),
                    material,
                    variable_inner_cylindrical_pressure_load,
                    pressure_fn,
                    quarter_open_ended_constraints,
                )
            if angular_divisions == 16:
                selected_solutions[element_name] = solution
            rows.append(
                finite_length_row(
                    solution,
                    reference,
                    reference_info,
                    angular_divisions,
                    monitors,
                    params,
                )
            )

    write_csv(OUT / "finite_length_end_effect_benchmark_results.csv", rows)
    write_finite_length_table(rows)
    profile_rows = finite_length_profile_rows(selected_solutions, reference, params)
    write_csv(OUT / "finite_length_ur_vs_z.csv", profile_rows)
    save_finite_length_mesh_bc_load(params)
    save_finite_length_model_bc(params)
    save_finite_length_error_plot(rows)
    save_finite_length_ur_plot(profile_rows)
    save_finite_length_stress_contour(selected_solutions, params)
    return rows, reference_info


def solve_case(
    name: str,
    mesh: Mesh,
    material: SolidMaterial,
    load_builder: Callable[[Mesh, Callable[[float, float], float]], np.ndarray],
    pressure_fn: Callable[[float, float], float],
    constraint_builder: Callable[[Mesh], dict[int, float]],
) -> BenchmarkSolution:
    K = assemble_stiffness(mesh, material.D)
    loads = load_builder(mesh, pressure_fn)
    result = solve_dirichlet(K, loads, constraint_builder(mesh))
    values = element_results(mesh, result.displacement, material.D)
    centers = element_center_coordinates(mesh)
    energy = 0.5 * float(result.displacement @ (K @ result.displacement))
    return BenchmarkSolution(
        name=name,
        mesh=mesh,
        displacement=result.displacement,
        stress=values["stress"],
        von_mises=values["von_mises"],
        centers=centers,
        energy=energy,
        loads=loads,
    )


def variable_inner_cylindrical_pressure_load(
    mesh: Mesh,
    pressure_fn: Callable[[float, float], float],
    quadrature_order: int = 4,
) -> np.ndarray:
    if mesh.dofs_per_node != 3:
        raise ValueError("cylindrical pressure requires a 3D mesh")
    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    element_type = mesh.element_type.upper()
    if element_type == "ANNULAR_SECTOR_SOLID":
        add_curved_inner_pressure(loads, mesh, pressure_fn, quadrature_order)
    elif element_type == "ANNULAR_SECTOR_TRIG_SOLID":
        add_trig_inner_pressure(loads, mesh, pressure_fn, max(4, quadrature_order))
    elif element_type == "ANNULAR_SECTOR_TRIG18_SOLID":
        add_trig18_inner_pressure(loads, mesh, pressure_fn, max(4, quadrature_order))
    elif element_type == "H8":
        add_h8_inner_pressure(loads, mesh, pressure_fn, quadrature_order)
    elif element_type == "H20":
        add_h20_inner_pressure(loads, mesh, pressure_fn, max(4, quadrature_order))
    else:
        raise ValueError(f"Unsupported mesh type for cylindrical pressure: {mesh.element_type}")
    return loads


def add_curved_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure_fn: Callable[[float, float], float],
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorSolidGeometry.from_nodes(center, coords)
        if not np.isclose(geometry.inner_radius, global_inner):
            continue
        local = np.zeros((8, 3), dtype=float)
        dA = geometry.inner_radius * geometry.angle * geometry.height
        for eta, wt in zip(points, weights):
            theta = geometry.theta_start + geometry.angle * float(eta)
            radial = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
            for zeta, wz in zip(points, weights):
                z = geometry.z_bottom + geometry.height * float(zeta)
                pressure = float(pressure_fn(theta, z))
                if pressure == 0.0:
                    continue
                N = annular_sector_solid_shape_functions(0.0, float(eta), float(zeta))
                local += pressure * wt * wz * dA * N[:, None] * radial
        scatter_vector_load(loads, conn, local)


def add_trig_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure_fn: Callable[[float, float], float],
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
        if not np.isclose(geometry.inner_radius, global_inner):
            continue
        local = np.zeros((12, 3), dtype=float)
        dA = geometry.inner_radius * geometry.angle * geometry.height
        for s, ws in zip(points, weights):
            theta = geometry.theta_start + geometry.angle * float(s)
            radial = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
            for t, wt in zip(points, weights):
                z = geometry.z_bottom + geometry.height * float(t)
                pressure = float(pressure_fn(theta, z))
                if pressure == 0.0:
                    continue
                N = annular_sector_trig_solid_shape_functions(0.0, float(s), float(t), geometry.angle)
                local += pressure * ws * wt * dA * N[:, None] * radial
        scatter_vector_load(loads, conn, local)


def add_trig18_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure_fn: Callable[[float, float], float],
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrig18SolidGeometry.from_nodes(center, coords)
        if not np.isclose(geometry.inner_radius, global_inner):
            continue
        local = np.zeros((18, 3), dtype=float)
        dA = geometry.inner_radius * geometry.angle * geometry.height
        for s, ws in zip(points, weights):
            theta = geometry.theta_start + geometry.angle * float(s)
            radial = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
            for t, wt in zip(points, weights):
                z = geometry.z_bottom + geometry.height * float(t)
                pressure = float(pressure_fn(theta, z))
                if pressure == 0.0:
                    continue
                N = annular_sector_trig18_solid_shape_functions(0.0, float(s), float(t), geometry.angle)
                local += pressure * ws * wt * dA * N[:, None] * radial
        scatter_vector_load(loads, conn, local)


def add_h8_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure_fn: Callable[[float, float], float],
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = leggauss(quadrature_order)
    face_ids = np.array([0, 3, 7, 4], dtype=int)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        face_coords = coords[face_ids]
        radii = np.linalg.norm(face_coords[:, :2] - center, axis=1)
        if not np.allclose(radii, global_inner):
            continue
        local = np.zeros((8, 3), dtype=float)
        for s, ws in zip(points, weights):
            for t, wt in zip(points, weights):
                N, dN_ds, dN_dt = q4_face_shape(float(s), float(t))
                x = N @ face_coords
                tangent_s = dN_ds @ face_coords
                tangent_t = dN_dt @ face_coords
                dA = np.linalg.norm(np.cross(tangent_s, tangent_t))
                theta = math.atan2(float(x[1] - center[1]), float(x[0] - center[0]))
                radial = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
                pressure = float(pressure_fn(theta, float(x[2])))
                if pressure == 0.0:
                    continue
                local[face_ids] += pressure * ws * wt * dA * N[:, None] * radial
        scatter_vector_load(loads, conn, local)


def add_h20_inner_pressure(
    loads: np.ndarray,
    mesh: Mesh,
    pressure_fn: Callable[[float, float], float],
    quadrature_order: int,
) -> None:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    global_inner = float(mesh.metadata["inner_radius"])
    points, weights = leggauss(quadrature_order)
    face_ids = np.array([0, 3, 7, 4, 11, 15, 19, 16], dtype=int)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        face_coords = coords[face_ids]
        radii = np.linalg.norm(face_coords[:, :2] - center, axis=1)
        if not np.allclose(radii, global_inner):
            continue
        local = np.zeros((20, 3), dtype=float)
        for eta, wt in zip(points, weights):
            for zeta, wz in zip(points, weights):
                N = h20_shape_functions(-1.0, float(eta), float(zeta))
                dN = h20_shape_derivatives(-1.0, float(eta), float(zeta))
                x = N @ coords
                tangent_eta = dN[1] @ coords
                tangent_zeta = dN[2] @ coords
                dA = np.linalg.norm(np.cross(tangent_eta, tangent_zeta))
                theta = math.atan2(float(x[1] - center[1]), float(x[0] - center[0]))
                radial = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
                pressure = float(pressure_fn(theta, float(x[2])))
                if pressure == 0.0:
                    continue
                local += pressure * wt * wz * dA * N[:, None] * radial
        scatter_vector_load(loads, conn, local)


def scatter_vector_load(loads: np.ndarray, conn: np.ndarray, local: np.ndarray) -> None:
    for local_id, node_id in enumerate(conn):
        i = int(node_id)
        loads[3 * i : 3 * i + 3] += local[local_id]


def q4_face_shape(s: float, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = 0.25 * np.array(
        [
            (1.0 - s) * (1.0 - t),
            (1.0 + s) * (1.0 - t),
            (1.0 + s) * (1.0 + t),
            (1.0 - s) * (1.0 + t),
        ],
        dtype=float,
    )
    dN_ds = 0.25 * np.array([-(1.0 - t), 1.0 - t, 1.0 + t, -(1.0 + t)], dtype=float)
    dN_dt = 0.25 * np.array([-(1.0 - s), -(1.0 + s), 1.0 + s, 1.0 - s], dtype=float)
    return N, dN_ds, dN_dt


def unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def smooth_pressure_patch(
    peak_pressure: float,
    theta_center: float,
    half_width: float,
) -> Callable[[float, float], float]:
    def pressure(theta: float, z: float) -> float:
        del z
        distance = angular_distance(theta, theta_center)
        if abs(distance) > half_width:
            return 0.0
        return 0.5 * peak_pressure * (1.0 + math.cos(math.pi * distance / half_width))

    return pressure


def smooth_double_pressure_patch(
    peak_pressure: float,
    theta_center: float,
    half_width: float,
) -> Callable[[float, float], float]:
    primary = smooth_pressure_patch(peak_pressure, theta_center, half_width)
    opposite = smooth_pressure_patch(peak_pressure, theta_center + np.pi, half_width)

    def pressure(theta: float, z: float) -> float:
        return primary(theta, z) + opposite(theta, z)

    return pressure


def angular_distance(theta: float, theta_center: float) -> float:
    return (theta - theta_center + np.pi) % (2.0 * np.pi) - np.pi


def full_cylinder_minimal_constraints(mesh: Mesh) -> dict[int, float]:
    center = np.asarray(mesh.metadata["center"], dtype=float)
    ri = float(mesh.metadata["inner_radius"])
    ro = float(mesh.metadata["outer_radius"])
    z0 = float(mesh.metadata["z_bottom"])
    node_a = nearest_node(mesh, ri, 0.0, z0, center)
    node_b = nearest_node(mesh, ro, 0.0, z0, center)
    node_c = nearest_node(mesh, ri, 0.5 * np.pi, z0, center)
    return {
        3 * node_a + 0: 0.0,
        3 * node_a + 1: 0.0,
        3 * node_a + 2: 0.0,
        3 * node_b + 1: 0.0,
        3 * node_b + 2: 0.0,
        3 * node_c + 2: 0.0,
    }


def quarter_open_ended_constraints(mesh: Mesh) -> dict[int, float]:
    prescribed: dict[int, float] = {}
    for node_id in mesh.node_sets["theta_start"]:
        prescribed[3 * int(node_id) + 1] = 0.0
    for node_id in mesh.node_sets["theta_end"]:
        prescribed[3 * int(node_id)] = 0.0

    center = np.asarray(mesh.metadata["center"], dtype=float)
    anchor = nearest_node(
        mesh,
        float(mesh.metadata["inner_radius"]),
        float(mesh.metadata["theta_start"]),
        float(mesh.metadata["z_bottom"]),
        center,
    )
    prescribed[3 * anchor + 2] = 0.0
    return prescribed


def nearest_node(mesh: Mesh, radius: float, theta: float, z: float, center: np.ndarray) -> int:
    point = np.array(
        [
            center[0] + radius * np.cos(theta),
            center[1] + radius * np.sin(theta),
            z,
        ],
        dtype=float,
    )
    return int(np.argmin(np.linalg.norm(mesh.nodes - point, axis=1)))


def element_factories():
    return (
        ("proposed8", annular_sector_solid_mesh),
        ("trig12", annular_sector_trig_solid_mesh),
        ("trig18", annular_sector_trig18_solid_mesh),
        ("H8", h8_annular_sector_solid_mesh),
        ("H20", h20_annular_sector_solid_mesh),
    )


def element_center_coordinates(mesh: Mesh) -> np.ndarray:
    element_type = mesh.element_type.upper()
    centers = []
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        if element_type == "ANNULAR_SECTOR_SOLID":
            geometry = AnnularSectorSolidGeometry.from_nodes(mesh.metadata["center"], coords)
            centers.append(annular_sector_solid_physical_coordinates(0.5, 0.5, 0.5, geometry))
        elif element_type == "ANNULAR_SECTOR_TRIG_SOLID":
            geometry = AnnularSectorTrigSolidGeometry.from_nodes(mesh.metadata["center"], coords)
            N = annular_sector_trig_solid_shape_functions(0.5, 0.5, 0.5, geometry.angle)
            centers.append(N @ coords)
        elif element_type == "ANNULAR_SECTOR_TRIG18_SOLID":
            geometry = AnnularSectorTrig18SolidGeometry.from_nodes(mesh.metadata["center"], coords)
            N = annular_sector_trig18_solid_shape_functions(0.5, 0.5, 0.5, geometry.angle)
            centers.append(N @ coords)
        elif element_type == "H8":
            centers.append(np.mean(coords, axis=0))
        elif element_type == "H20":
            centers.append(h20_shape_functions(0.0, 0.0, 0.0) @ coords)
        else:
            raise ValueError(f"Unsupported element type: {mesh.element_type}")
    return np.asarray(centers, dtype=float)


def partial_pressure_monitors(params: dict, theta_center: float) -> dict[str, tuple[float, float, float]]:
    z_mid = params["height"] * 0.5
    return {
        "patch_inner": (params["inner_radius"], theta_center, z_mid),
        "patch_outer": (params["outer_radius"], theta_center, z_mid),
        "away_inner": (params["inner_radius"], theta_center + np.pi, z_mid),
        "side_inner": (params["inner_radius"], 0.0, z_mid),
    }


def finite_length_monitors(params: dict) -> dict[str, tuple[float, float, float]]:
    theta = 0.25 * np.pi
    return {
        "inner_mid": (params["inner_radius"], theta, 0.5 * params["height"]),
        "outer_mid": (params["outer_radius"], theta, 0.5 * params["height"]),
        "inner_end": (params["inner_radius"], theta, 0.0),
        "outer_end": (params["outer_radius"], theta, 0.0),
    }


def partial_pressure_row(
    solution: BenchmarkSolution,
    reference: BenchmarkSolution,
    reference_info: dict,
    angular_divisions: int,
    monitors: dict[str, tuple[float, float, float]],
    params: dict,
    theta_center: float,
    half_width: float,
) -> dict:
    row = common_error_row(solution, reference, reference_info, angular_divisions, params)
    for label, point in monitors.items():
        value = radial_displacement_at(solution, point)
        ref_value = radial_displacement_at(reference, point)
        row[f"ur_{label}"] = value
        row[f"ur_{label}_reference"] = ref_value
        row[f"ur_{label}_abs_error"] = abs(value - ref_value)
    patch_stats = patch_von_mises_stats(solution, params, theta_center, half_width)
    ref_patch_stats = patch_von_mises_stats(reference, params, theta_center, half_width)
    for key, value in patch_stats.items():
        row[key] = value
        row[f"{key}_reference"] = ref_patch_stats[key]
        row[f"{key}_relative_error"] = relative_scalar_error(value, ref_patch_stats[key])
    return row


def finite_length_row(
    solution: BenchmarkSolution,
    reference: BenchmarkSolution,
    reference_info: dict,
    angular_divisions: int,
    monitors: dict[str, tuple[float, float, float]],
    params: dict,
) -> dict:
    row = common_error_row(solution, reference, reference_info, angular_divisions, params)
    for label, point in monitors.items():
        value = radial_displacement_at(solution, point)
        ref_value = radial_displacement_at(reference, point)
        row[f"ur_{label}"] = value
        row[f"ur_{label}_reference"] = ref_value
        row[f"ur_{label}_abs_error"] = abs(value - ref_value)

    stress_stats = finite_length_stress_stats(solution, params)
    ref_stress_stats = finite_length_stress_stats(reference, params)
    for key, value in stress_stats.items():
        row[key] = value
        row[f"{key}_reference"] = ref_stress_stats[key]
        row[f"{key}_relative_error"] = relative_scalar_error(value, ref_stress_stats[key])
    return row


def common_error_row(
    solution: BenchmarkSolution,
    reference: BenchmarkSolution,
    reference_info: dict,
    angular_divisions: int,
    params: dict,
) -> dict:
    displacement_error, max_match_distance = nodal_displacement_error(
        solution,
        reference,
        params,
        int(reference_info["reference_angular_divisions"]),
    )
    return {
        "element": solution.name,
        "angular_divisions": angular_divisions,
        "nodes": len(solution.mesh.nodes),
        "elements": len(solution.mesh.elements),
        "dof": solution.dof,
        "strain_energy": solution.energy,
        "reference_dof": reference_info["reference_dof"],
        "reference_energy": reference_info["reference_energy"],
        "reference_energy_stability_difference": reference_info["stability_energy_difference"],
        "relative_strain_energy_error": relative_scalar_error(solution.energy, reference.energy),
        "relative_nodal_displacement_error": displacement_error,
        "max_reference_node_match_distance": max_match_distance,
    }


def nodal_displacement_error(
    solution: BenchmarkSolution,
    reference: BenchmarkSolution,
    params: dict,
    reference_angular_divisions: int,
) -> tuple[float, float]:
    u = solution.displacement.reshape((-1, 3))
    if reference.mesh.element_type.upper() == "H20":
        u_ref, distances = sample_h20_reference_displacements(
            reference,
            solution.mesh.nodes,
            params,
            reference_angular_divisions,
        )
    else:
        tree = cKDTree(reference.mesh.nodes)
        distances, indices = tree.query(solution.mesh.nodes)
        u_ref = reference.displacement.reshape((-1, 3))[indices]
    diff = u - u_ref
    numerator = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    denominator = float(np.max(np.linalg.norm(reference.displacement.reshape((-1, 3)), axis=1)))
    return numerator / denominator, float(np.max(distances))


def sample_h20_reference_displacements(
    reference: BenchmarkSolution,
    points: np.ndarray,
    params: dict,
    angular_divisions: int,
) -> tuple[np.ndarray, np.ndarray]:
    ref_u = reference.displacement.reshape((-1, 3))
    sampled = np.zeros((len(points), 3), dtype=float)
    residuals = np.zeros(len(points), dtype=float)
    for i, point in enumerate(points):
        conn, natural = locate_cylindrical_h20_element(reference.mesh, point, params, angular_divisions)
        coords = reference.mesh.nodes[conn]
        natural, residual = invert_h20_natural_coordinates(coords, point, natural)
        N = h20_shape_functions(*natural)
        sampled[i] = N @ ref_u[conn]
        residuals[i] = residual
    return sampled, residuals


def locate_cylindrical_h20_element(
    mesh: Mesh,
    point: np.ndarray,
    params: dict,
    angular_divisions: int,
) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    x, y, z = map(float, point)
    radius = float(np.linalg.norm(np.array([x, y]) - center))
    theta = math.atan2(y - center[1], x - center[0])

    ri = float(params["inner_radius"])
    ro = float(params["outer_radius"])
    theta_start = float(params["theta_start"])
    theta_end = float(params["theta_end"])
    z_bottom = float(mesh.metadata["z_bottom"])
    z_top = float(mesh.metadata["z_top"])
    radial_divisions = int(params["radial_divisions"])
    axial_divisions = int(params["axial_divisions"])
    angle = theta_end - theta_start

    if bool(mesh.metadata.get("periodic_angle", False)):
        theta_rel = (theta - theta_start) % angle
    else:
        theta_rel = min(max(theta - theta_start, 0.0), angle)
    radial_rel = min(max((radius - ri) / (ro - ri), 0.0), 1.0)
    axial_rel = min(max((z - z_bottom) / (z_top - z_bottom), 0.0), 1.0)

    radial_pos = radial_rel * radial_divisions
    angular_pos = theta_rel / angle * angular_divisions
    axial_pos = axial_rel * axial_divisions
    ir = min(int(math.floor(radial_pos)), radial_divisions - 1)
    ia = min(int(math.floor(angular_pos)), angular_divisions - 1)
    iz = min(int(math.floor(axial_pos)), axial_divisions - 1)

    xi = 2.0 * (radial_pos - ir) - 1.0
    eta = 2.0 * (angular_pos - ia) - 1.0
    zeta = 2.0 * (axial_pos - iz) - 1.0
    element_id = (iz * radial_divisions + ir) * angular_divisions + ia
    return mesh.elements[element_id], np.array([xi, eta, zeta], dtype=float)


def invert_h20_natural_coordinates(
    coords: np.ndarray,
    point: np.ndarray,
    initial: np.ndarray,
) -> tuple[np.ndarray, float]:
    natural = np.asarray(initial, dtype=float).copy()
    for _ in range(10):
        N = h20_shape_functions(*natural)
        dN = h20_shape_derivatives(*natural)
        current = N @ coords
        residual = np.asarray(point, dtype=float) - current
        if np.linalg.norm(residual) < 1e-11:
            break
        jacobian = np.column_stack((dN[0] @ coords, dN[1] @ coords, dN[2] @ coords))
        try:
            delta = np.linalg.solve(jacobian, residual)
        except np.linalg.LinAlgError:
            break
        natural += delta
        if np.linalg.norm(delta) < 1e-12:
            break
    natural = np.clip(natural, -1.0, 1.0)
    residual = np.linalg.norm(h20_shape_functions(*natural) @ coords - point)
    return natural, float(residual)


def radial_displacement_at(solution: BenchmarkSolution, point: tuple[float, float, float]) -> float:
    r, theta, z = point
    center = np.asarray(solution.mesh.metadata["center"], dtype=float)
    node = nearest_node(solution.mesh, r, theta, z, center)
    displacement = solution.displacement.reshape((-1, 3))[node]
    radial = np.array([np.cos(theta), np.sin(theta)], dtype=float)
    return float(displacement[:2] @ radial)


def patch_von_mises_stats(
    solution: BenchmarkSolution,
    params: dict,
    theta_center: float,
    half_width: float,
) -> dict[str, float]:
    centers = solution.centers
    radii = np.linalg.norm(centers[:, :2], axis=1)
    theta = np.arctan2(centers[:, 1], centers[:, 0])
    distance = np.abs([angular_distance(float(t), theta_center) for t in theta])
    radial_limit = params["inner_radius"] + 0.35 * (params["outer_radius"] - params["inner_radius"])
    mask = (radii <= radial_limit) & (distance <= 1.5 * half_width)
    values = solution.von_mises[mask] if np.any(mask) else solution.von_mises
    return {
        "patch_von_mises_max": float(np.max(values)),
        "patch_von_mises_p95": float(np.percentile(values, 95.0)),
    }


def finite_length_stress_stats(solution: BenchmarkSolution, params: dict) -> dict[str, float]:
    cylindrical = cartesian_to_cylindrical_stress(solution.stress, solution.centers)
    radii = np.linalg.norm(solution.centers[:, :2], axis=1)
    z = solution.centers[:, 2]
    ri = params["inner_radius"]
    thickness = params["outer_radius"] - params["inner_radius"]
    inner_mask = radii <= ri + 0.35 * thickness
    mid_mask = inner_mask & (np.abs(z - 0.5 * params["height"]) <= 0.20 * params["height"])
    end_mask = inner_mask & (z <= 0.20 * params["height"])
    return {
        "sigma_z_inner_mid_mean": safe_mean(cylindrical[mid_mask, 2]),
        "sigma_z_inner_end_mean": safe_mean(cylindrical[end_mask, 2]),
        "von_mises_inner_mid_p95": safe_percentile(solution.von_mises[mid_mask], 95.0),
        "von_mises_inner_end_p95": safe_percentile(solution.von_mises[end_mask], 95.0),
    }


def safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else float("nan")


def safe_percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if values.size else float("nan")


def relative_scalar_error(value: float, reference: float) -> float:
    denominator = max(abs(reference), np.finfo(float).eps)
    return float(abs(value - reference) / denominator)


def cartesian_to_cylindrical_stress(stress: np.ndarray, points: np.ndarray) -> np.ndarray:
    theta = np.arctan2(points[:, 1], points[:, 0])
    sx = stress[:, 0]
    sy = stress[:, 1]
    sz = stress[:, 2]
    txy = stress[:, 3]
    c = np.cos(theta)
    s = np.sin(theta)
    sigma_r = c * c * sx + s * s * sy + 2.0 * c * s * txy
    sigma_theta = s * s * sx + c * c * sy - 2.0 * c * s * txy
    sigma_rtheta = -c * s * sx + c * s * sy + (c * c - s * s) * txy
    return np.stack([sigma_r, sigma_theta, sz, sigma_rtheta], axis=-1)


def finite_length_profile_rows(
    selected_solutions: dict[str, BenchmarkSolution],
    reference: BenchmarkSolution,
    params: dict,
) -> list[dict]:
    rows = []
    theta = 0.25 * np.pi
    for radius_label, radius in (("inner", params["inner_radius"]), ("outer", params["outer_radius"])):
        for label, solution in [*selected_solutions.items(), ("H20 reference", reference)]:
            z_values = sorted(np.unique(np.round(solution.mesh.nodes[:, 2], 12)))
            for z in z_values:
                value = radial_displacement_at(solution, (radius, theta, float(z)))
                rows.append(
                    {
                        "element": label,
                        "radius_label": radius_label,
                        "radius": radius,
                        "z": float(z),
                        "radial_displacement": value,
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_partial_pressure_table(rows: list[dict]) -> None:
    write_latex_error_table(
        OUT / "partial_pressure_benchmark_table.tex",
        "angular_divisions",
        rows,
        "Non-axisymmetric pressure patch",
    )
    write_metric_table(
        OUT / "partial_pressure_energy_error_table.tex",
        rows,
        "relative_strain_energy_error",
        r"$e_U$",
    )
    write_metric_table(
        OUT / "partial_pressure_displacement_error_table.tex",
        rows,
        "relative_nodal_displacement_error",
        r"$e_u$",
    )


def write_finite_length_table(rows: list[dict]) -> None:
    write_latex_error_table(
        OUT / "finite_length_end_effect_benchmark_table.tex",
        "angular_divisions",
        rows,
        "Finite-length end effects",
    )
    write_metric_table(
        OUT / "finite_length_energy_error_table.tex",
        rows,
        "relative_strain_energy_error",
        r"$e_U$",
    )
    write_metric_table(
        OUT / "finite_length_displacement_error_table.tex",
        rows,
        "relative_nodal_displacement_error",
        r"$e_u$",
    )


def write_latex_error_table(path: Path, case_key: str, rows: list[dict], title: str) -> None:
    del title
    grouped: dict[int, dict[str, dict]] = {}
    for row in rows:
        grouped.setdefault(int(row[case_key]), {})[row["element"]] = row
    lines = [
        r"\begin{tabular}{r l r c c c}",
        r"\hline",
        r"$N_\theta$ & Element & DOF & $e_U$ & $e_u$ & ref. match \\",
        r"\hline",
    ]
    for case in sorted(grouped):
        for element in element_order():
            row = grouped[case][element]
            lines.append(
                f"{case} & {element} & {int(row['dof'])} & "
                f"{row['relative_strain_energy_error']:.3e} & "
                f"{row['relative_nodal_displacement_error']:.3e} & "
                f"{row['max_reference_node_match_distance']:.3e} \\\\"
            )
        if case != max(grouped):
            lines.append(r"\hline")
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def write_metric_table(path: Path, rows: list[dict], metric: str, metric_label: str) -> None:
    grouped: dict[int, dict[str, dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["angular_divisions"]), {})[row["element"]] = row
    lines = [
        r"\begin{tabular}{r l r c}",
        r"\toprule",
        rf"$N_\theta$ & Element & DOF & {metric_label} \\",
        r"\midrule",
    ]
    cases = sorted(grouped)
    for case_index, case in enumerate(cases):
        for element in element_order():
            row = grouped[case][element]
            value = "0" if row[metric] == 0.0 else f"${scientific_latex(row[metric])}$"
            lines.append(f"{case} & {element} & {int(row['dof'])} & {value} \\\\")
        if case_index != len(cases) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def element_order() -> tuple[str, ...]:
    return ("proposed8", "trig12", "trig18", "H8", "H20")


def scientific_latex(value: float) -> str:
    mantissa, exponent = f"{value:.3e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def write_reference_stability_table(items: list[dict]) -> None:
    write_csv(OUT / "additional_benchmark_reference_stability.csv", items)
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\hline",
        r"Benchmark & Ref. $N_\theta$ & Ref. DOF & Check $N_\theta$ & Energy diff. \\",
        r"\hline",
    ]
    for item in items:
        lines.append(
            f"{item['benchmark']} & "
            f"{int(item['reference_angular_divisions'])} & "
            f"{int(item['reference_dof'])} & "
            f"{int(item['stability_angular_divisions'])} & "
            f"{item['stability_energy_difference']:.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path = OUT / "additional_benchmark_reference_stability_table.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def save_partial_pressure_distribution(pressure_fn: Callable[[float, float], float]) -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, 721)
    pressure = np.array([pressure_fn(float(t), 0.0) for t in theta])
    rows = [
        {"theta_rad": float(t), "theta_deg": float(np.degrees(t)), "pressure": float(p)}
        for t, p in zip(theta, pressure)
    ]
    write_csv(OUT / "partial_pressure_distribution.csv", rows)

    fig, ax = plt.subplots(figsize=(6.6, 3.8), constrained_layout=True)
    ax.plot(np.degrees(theta), pressure / 1.0e6, linewidth=2.2)
    ax.set_xlabel(r"circumferential coordinate $\theta$ [deg]")
    ax.set_ylabel("pressure [MPa]")
    ax.set_title("self-equilibrated smooth pressure patches")
    ax.grid(True, linewidth=0.4, alpha=0.35)
    save_figure(fig, OUT / "partial_pressure_distribution")


def save_partial_pressure_mesh_bc_load(
    params: dict,
    pressure_fn: Callable[[float, float], float],
    theta_center: float,
    half_width: float,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.6), constrained_layout=True)
    ri = params["inner_radius"]
    ro = params["outer_radius"]
    radial_divisions = params["radial_divisions"]
    angular_divisions = 32
    radii = np.linspace(ri, ro, radial_divisions + 1)
    theta = np.linspace(0.0, 2.0 * np.pi, 721)

    for patch_center in (theta_center, theta_center + np.pi):
        patch_theta = np.linspace(patch_center - half_width, patch_center + half_width, 100)
        outer_patch = np.column_stack((ro * np.cos(patch_theta), ro * np.sin(patch_theta)))
        inner_patch = np.column_stack((ri * np.cos(patch_theta[::-1]), ri * np.sin(patch_theta[::-1])))
        patch_xy = np.vstack((outer_patch, inner_patch))
        label = "loaded patches" if np.isclose(patch_center, theta_center) else None
        ax.fill(patch_xy[:, 0], patch_xy[:, 1], color="#f6ad55", alpha=0.24, label=label)

    for radius in radii:
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="#4a5568", linewidth=0.8)
    for t in np.linspace(0.0, 2.0 * np.pi, angular_divisions, endpoint=False):
        ax.plot(
            [ri * np.cos(t), ro * np.cos(t)],
            [ri * np.sin(t), ro * np.sin(t)],
            color="#718096",
            linewidth=0.55,
            alpha=0.75,
        )

    for patch_center in (theta_center, theta_center + np.pi):
        for t in np.linspace(patch_center - 0.75 * half_width, patch_center + 0.75 * half_width, 7):
            p = pressure_fn(float(t), 0.0)
            length = 0.16 * p / 5.0e6
            x0 = ri * np.cos(t)
            y0 = ri * np.sin(t)
            ax.arrow(
                x0,
                y0,
                length * np.cos(t),
                length * np.sin(t),
                width=0.008,
                head_width=0.045,
                head_length=0.045,
                color="#dd6b20",
                length_includes_head=True,
            )

    restraints = [
        (ri, 0.0, r"$u_x,u_y,u_z=0$"),
        (ro, 0.0, r"$u_y,u_z=0$"),
        (ri, 0.5 * np.pi, r"$u_z=0$"),
    ]
    for radius, t, label in restraints:
        x = radius * np.cos(t)
        y = radius * np.sin(t)
        ax.scatter([x], [y], marker="s", s=64, color="#2b6cb0", zorder=5)
        ax.annotate(label, (x, y), xytext=(7, 7), textcoords="offset points", fontsize=8)

    ax.plot([], [], color="#4a5568", linewidth=0.9, label="annular mesh")
    ax.plot([], [], color="#dd6b20", linewidth=2.6, label="radial pressure")
    ax.scatter([], [], marker="s", s=64, color="#2b6cb0", label="point restraints")
    ax.set_aspect("equal")
    ax.set_xlim(-1.18 * ro, 1.18 * ro)
    ax.set_ylim(-1.18 * ro, 1.18 * ro)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("full-cylinder mesh, double pressure patches, and point restraints")
    ax.grid(True, linewidth=0.35, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    save_figure(fig, OUT / "partial_pressure_mesh_bc_load")


def save_partial_pressure_error_plot(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), constrained_layout=True)
    plot_error_vs_dof(axes[0], rows, "relative_strain_energy_error", "relative strain energy error")
    plot_error_vs_dof(axes[1], rows, "relative_nodal_displacement_error", "relative nodal displacement error")
    fig.suptitle("non-axisymmetric pressure-patch benchmark")
    save_figure(fig, OUT / "partial_pressure_error_vs_dof")


def save_finite_length_error_plot(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), constrained_layout=True)
    plot_error_vs_dof(axes[0], rows, "relative_strain_energy_error", "relative strain energy error")
    plot_error_vs_dof(axes[1], rows, "relative_nodal_displacement_error", "relative nodal displacement error")
    fig.suptitle("finite-length end-effect benchmark")
    save_figure(fig, OUT / "finite_length_error_vs_dof")


def plot_error_vs_dof(ax, rows: list[dict], key: str, ylabel: str) -> None:
    styles = {
        "proposed8": {"marker": "o", "label": "proposed8"},
        "trig12": {"marker": "D", "label": "trig12"},
        "trig18": {"marker": "P", "label": "trig18"},
        "H8": {"marker": "s", "label": "H8"},
        "H20": {"marker": "^", "label": "H20"},
    }
    for element, style in styles.items():
        data = [row for row in rows if row["element"] == element and row[key] > 0.0]
        data.sort(key=lambda row: row["dof"])
        ax.plot([row["dof"] for row in data], [row[key] for row in data], linewidth=2.0, **style)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total displacement DOF")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax.legend(fontsize=8)


def save_partial_pressure_displacement_contour(
    solutions: dict[str, BenchmarkSolution],
    params: dict,
) -> None:
    elements = element_order()
    fig, axes = plt.subplots(1, 5, figsize=(18.2, 3.9), constrained_layout=True)
    z_mid = 0.5 * params["height"]
    values_by_element = {}
    for element, solution in solutions.items():
        nodes = solution.mesh.nodes
        mask = np.isclose(nodes[:, 2], z_mid)
        uvw = solution.displacement.reshape((-1, 3))
        radii = np.linalg.norm(nodes[:, :2], axis=1)
        radial = nodes[:, :2] / radii[:, None]
        ur = np.sum(uvw[:, :2] * radial, axis=1)
        values_by_element[element] = (nodes[mask], ur[mask])
    vmin, vmax = shared_limits([values for _, values in values_by_element.values()])
    for ax, element in zip(axes, elements):
        nodes, values = values_by_element[element]
        sc = plot_annular_contour(
            ax,
            nodes[:, :2],
            values * 1.0e6,
            vmin * 1.0e6,
            vmax * 1.0e6,
            params["inner_radius"],
            params["outer_radius"],
            "viridis",
        )
        ax.set_title(element)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        fig.colorbar(sc, ax=ax, shrink=0.82, label=r"$u_R$ [$\mu$m]")
    fig.suptitle("radial displacement at mid-height, pressure-patch benchmark")
    save_figure(fig, OUT / "partial_pressure_radial_displacement_contour")


def save_partial_pressure_stress_contour(
    solutions: dict[str, BenchmarkSolution],
    params: dict,
) -> None:
    elements = element_order()
    fig, axes = plt.subplots(1, 5, figsize=(18.2, 3.9), constrained_layout=True)
    values_by_element = {
        element: averaged_xy_values(solution.centers[:, :2], solution.von_mises)
        for element, solution in solutions.items()
    }
    vmin, vmax = shared_limits([values for _, values in values_by_element.values()])
    for ax, element in zip(axes, elements):
        xy, values = values_by_element[element]
        sc = plot_annular_contour(
            ax,
            xy,
            values / 1.0e6,
            vmin / 1.0e6,
            vmax / 1.0e6,
            params["inner_radius"],
            params["outer_radius"],
            "magma",
        )
        ax.set_title(element)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        fig.colorbar(sc, ax=ax, shrink=0.82, label=r"$\sigma_{vm}$ [MPa]")
    fig.suptitle("von Mises stress, pressure-patch benchmark")
    save_figure(fig, OUT / "partial_pressure_stress_contour")


def save_finite_length_model_bc(params: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.0), constrained_layout=True)
    ri = params["inner_radius"]
    ro = params["outer_radius"]
    h = params["height"]
    ax.fill_between([ri, ro], [0.0, 0.0], [h, h], color="#edf2f7", edgecolor="#2d3748")
    z_arrows = np.linspace(0.12 * h, 0.88 * h, 5)
    for z in z_arrows:
        ax.arrow(ri - 0.12, z, 0.09, 0.0, width=0.004, head_width=0.035, color="#1f77b4")
    ax.text(ri - 0.18, 0.5 * h, "internal\npressure", ha="right", va="center", color="#1f77b4")
    ax.text(0.5 * (ri + ro), h + 0.06, "traction-free end", ha="center", va="bottom")
    ax.text(0.5 * (ri + ro), -0.08, "traction-free end, one axial anchor", ha="center", va="top")
    ax.text(ro + 0.05, 0.5 * h, "quarter model\nsymmetry in theta", va="center")
    ax.set_xlim(ri - 0.28, ro + 0.45)
    ax.set_ylim(-0.14, h + 0.16)
    ax.set_xlabel("radius [m]")
    ax.set_ylabel("z [m]")
    ax.set_title("finite-length open-ended cylinder benchmark")
    ax.grid(True, linewidth=0.4, alpha=0.25)
    save_figure(fig, OUT / "finite_length_model_bc")


def save_finite_length_mesh_bc_load(params: dict) -> None:
    fig = plt.figure(figsize=(8.0, 6.2), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ri = params["inner_radius"]
    ro = params["outer_radius"]
    h = params["height"]
    theta_start = params["theta_start"]
    theta_end = params["theta_end"]
    radial_divisions = params["radial_divisions"]
    axial_divisions = params["axial_divisions"]
    angular_divisions = 8

    radii = np.linspace(ri, ro, radial_divisions + 1)
    theta_values = np.linspace(theta_start, theta_end, angular_divisions + 1)
    z_values = np.linspace(0.0, h, axial_divisions + 1)

    for radius in radii:
        for z in z_values:
            x = radius * np.cos(theta_values)
            y = radius * np.sin(theta_values)
            ax.plot(x, y, np.full_like(x, z), color="#4a5568", linewidth=0.8)
    for radius in radii:
        for theta in theta_values:
            ax.plot(
                [radius * np.cos(theta), radius * np.cos(theta)],
                [radius * np.sin(theta), radius * np.sin(theta)],
                [0.0, h],
                color="#718096",
                linewidth=0.55,
            )
    for z in z_values:
        for theta in theta_values:
            ax.plot(
                [ri * np.cos(theta), ro * np.cos(theta)],
                [ri * np.sin(theta), ro * np.sin(theta)],
                [z, z],
                color="#718096",
                linewidth=0.55,
            )

    z_arrow = np.linspace(0.15 * h, 0.85 * h, 5)
    theta_arrow = np.linspace(theta_start + 0.15, theta_end - 0.15, 4)
    for z in z_arrow:
        for theta in theta_arrow:
            x = ri * np.cos(theta)
            y = ri * np.sin(theta)
            ax.quiver(
                x,
                y,
                z,
                0.13 * np.cos(theta),
                0.13 * np.sin(theta),
                0.0,
                color="#dd6b20",
                arrow_length_ratio=0.35,
                linewidth=0.8,
            )

    for theta, label, color in (
        (theta_start, r"$u_y=0$", "#2b6cb0"),
        (theta_end, r"$u_x=0$", "#805ad5"),
    ):
        zz, rr = np.meshgrid(np.array([0.0, h]), np.array([ri, ro]))
        xx = rr * np.cos(theta)
        yy = rr * np.sin(theta)
        ax.plot_surface(xx, yy, zz, alpha=0.13, color=color, linewidth=0)
        ax.text(ro * np.cos(theta), ro * np.sin(theta), 0.55 * h, label, color=color)

    anchor = (ri * np.cos(theta_start), ri * np.sin(theta_start), 0.0)
    ax.scatter([anchor[0]], [anchor[1]], [anchor[2]], marker="s", s=55, color="#1a202c")
    ax.text(anchor[0], anchor[1], anchor[2] - 0.10 * h, r"axial anchor $u_z=0$", color="#1a202c")

    ax.text(0.72 * ro, 0.38 * ro, h + 0.10, "traction-free end", color="#2d3748")
    ax.text(0.72 * ro, 0.38 * ro, -0.14, "traction-free end", color="#2d3748")
    ax.text(0.43, 0.43, 0.50 * h, "internal pressure", color="#dd6b20")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("quarter-cylinder mesh, symmetry constraints, and pressure load")
    ax.view_init(elev=24, azim=-54)
    ax.set_box_aspect((1.0, 1.0, 1.2))
    save_figure(fig, OUT / "finite_length_mesh_bc_load")


def save_finite_length_ur_plot(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0), constrained_layout=True)
    for ax, radius_label in zip(axes, ("inner", "outer")):
        for element, style in (
            ("proposed8", {"marker": "o"}),
            ("trig12", {"marker": "D"}),
            ("trig18", {"marker": "P"}),
            ("H8", {"marker": "s"}),
            ("H20", {"marker": "^"}),
            ("H20 reference", {"marker": None, "color": "black"}),
        ):
            data = [
                row
                for row in rows
                if row["radius_label"] == radius_label and row["element"] == element
            ]
            data.sort(key=lambda row: row["z"])
            ax.plot(
                [row["z"] for row in data],
                [row["radial_displacement"] * 1.0e6 for row in data],
                label=element,
                linewidth=2.8 if element == "H20 reference" else 1.8,
                **style,
            )
        ax.set_xlabel("z [m]")
        ax.set_ylabel(r"$u_R$ [$\mu$m]")
        ax.set_title(f"{radius_label} surface")
        ax.grid(True, linewidth=0.4, alpha=0.35)
        ax.legend(fontsize=8)
    fig.suptitle("radial displacement along the cylinder axis")
    save_figure(fig, OUT / "finite_length_ur_vs_z")


def save_finite_length_stress_contour(
    solutions: dict[str, BenchmarkSolution],
    params: dict,
) -> None:
    elements = element_order()
    fig, axes = plt.subplots(1, 5, figsize=(18.2, 4.0), constrained_layout=True)
    values_by_element = {}
    for element, solution in solutions.items():
        profile = averaged_rz_stress(solution)
        values_by_element[element] = profile
    vmin, vmax = shared_limits([profile["sigma_z"] for profile in values_by_element.values()])
    for ax, element in zip(axes, elements):
        profile = values_by_element[element]
        sc = ax.scatter(profile["r"], profile["z"], c=profile["sigma_z"] / 1.0e6, s=28, cmap="coolwarm")
        sc.set_clim(vmin / 1.0e6, vmax / 1.0e6)
        ax.set_title(element)
        ax.set_xlim(params["inner_radius"], params["outer_radius"])
        ax.set_ylim(0.0, params["height"])
        ax.set_xlabel("radius [m]")
        ax.set_ylabel("z [m]")
        fig.colorbar(sc, ax=ax, shrink=0.82, label=r"$\sigma_z$ [MPa]")
    fig.suptitle("axial stress distribution, finite-length benchmark")
    save_figure(fig, OUT / "finite_length_stress_contour")


def averaged_rz_stress(solution: BenchmarkSolution) -> dict[str, np.ndarray]:
    cylindrical = cartesian_to_cylindrical_stress(solution.stress, solution.centers)
    radii = np.linalg.norm(solution.centers[:, :2], axis=1)
    z = solution.centers[:, 2]
    groups: dict[tuple[float, float], list[int]] = {}
    for i, (radius, zi) in enumerate(zip(radii, z)):
        groups.setdefault((round(float(radius), 8), round(float(zi), 8)), []).append(i)
    data = {"r": [], "z": [], "sigma_z": []}
    for (radius, zi), ids in sorted(groups.items()):
        data["r"].append(radius)
        data["z"].append(zi)
        data["sigma_z"].append(float(np.mean(cylindrical[ids, 2])))
    return {key: np.asarray(values, dtype=float) for key, values in data.items()}


def shared_limits(arrays: list[np.ndarray]) -> tuple[float, float]:
    values = np.concatenate([np.asarray(array, dtype=float).reshape(-1) for array in arrays])
    return float(np.min(values)), float(np.max(values))


def averaged_xy_values(xy: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    groups: dict[tuple[float, float], list[int]] = {}
    for i, point in enumerate(xy):
        groups.setdefault((round(float(point[0]), 10), round(float(point[1]), 10)), []).append(i)

    averaged_xy = []
    averaged_values = []
    for key, ids in sorted(groups.items()):
        averaged_xy.append(key)
        averaged_values.append(float(np.mean(values[ids])))
    return np.asarray(averaged_xy, dtype=float), np.asarray(averaged_values, dtype=float)


def plot_annular_contour(
    ax,
    xy: np.ndarray,
    values: np.ndarray,
    vmin: float,
    vmax: float,
    inner_radius: float,
    outer_radius: float,
    cmap: str,
):
    triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1])
    triangles = triangulation.triangles
    centroids = xy[triangles].mean(axis=1)
    centroid_radii = np.linalg.norm(centroids, axis=1)
    mask = (centroid_radii < inner_radius) | (centroid_radii > outer_radius)
    triangulation.set_mask(mask)
    levels = np.linspace(vmin, vmax, 18)
    contour = ax.tricontourf(triangulation, values, levels=levels, cmap=cmap, extend="both")
    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    for radius in (inner_radius, outer_radius):
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="#1a202c", linewidth=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-1.05 * outer_radius, 1.05 * outer_radius)
    ax.set_ylim(-1.05 * outer_radius, 1.05 * outer_radius)
    return contour


def save_figure(fig, path_without_suffix: Path) -> None:
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    png = path_without_suffix.with_suffix(".png")
    pdf = path_without_suffix.with_suffix(".pdf")
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"saved: {png}")
    print(f"saved: {pdf}")


def print_summary(partial_rows: list[dict], finite_rows: list[dict]) -> None:
    def best(rows: list[dict], key: str, element: str) -> dict:
        candidates = [row for row in rows if row["element"] == element]
        return min(candidates, key=lambda row: row[key])

    partial_best = best(partial_rows, "relative_strain_energy_error", "trig12")
    partial_best18 = best(partial_rows, "relative_strain_energy_error", "trig18")
    finite_best = best(finite_rows, "relative_strain_energy_error", "trig12")
    finite_best18 = best(finite_rows, "relative_strain_energy_error", "trig18")
    print("\nAdditional benchmark summary")
    print(
        "partial pressure: best trig12 energy error "
        f"{partial_best['relative_strain_energy_error']:.3e} at Ntheta={partial_best['angular_divisions']}"
    )
    print(
        "partial pressure: best trig18 energy error "
        f"{partial_best18['relative_strain_energy_error']:.3e} at Ntheta={partial_best18['angular_divisions']}"
    )
    print(
        "finite length: best trig12 energy error "
        f"{finite_best['relative_strain_energy_error']:.3e} at Ntheta={finite_best['angular_divisions']}"
    )
    print(
        "finite length: best trig18 energy error "
        f"{finite_best18['relative_strain_energy_error']:.3e} at Ntheta={finite_best18['angular_divisions']}"
    )


if __name__ == "__main__":
    main()
