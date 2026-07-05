from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorGeometry,
    AnnularSectorTrigGeometry,
    PlaneStressMaterial,
    annular_sector_B_matrix,
    annular_sector_mesh,
    annular_sector_physical_coordinates,
    annular_sector_shape_functions,
    annular_sector_trig_B_matrix,
    annular_sector_trig_mesh,
    annular_sector_trig_shape_functions,
    assemble_stiffness,
    q4_annular_sector_mesh,
    solve_dirichlet,
)
from plate_element.elements import q4_B_matrix  # noqa: E402
from plate_element.solver import element_dofs  # noqa: E402

OUT = ROOT / "output" / "lame_2d"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    params = {
        "inner_radius": 0.5,
        "outer_radius": 1.0,
        "theta_start": 0.0,
        "theta_end": 0.5 * math.pi,
    }
    pressure = 1.0e6
    thickness = 1.0
    material = PlaneStressMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    levels = [
        ("N1", 1, 1),
        ("N2", 2, 2),
        ("N4", 4, 4),
        ("N8", 8, 8),
        ("N16", 16, 16),
    ]
    mesh_builders = [
        ("AS6", annular_sector_trig_mesh),
        ("curved4", annular_sector_mesh),
        ("Q4 chordal", q4_annular_sector_mesh),
    ]

    rows: list[dict[str, float | int | str]] = []
    meshes_for_plot = {}
    for label, radial_divisions, angular_divisions in levels:
        for element_name, builder in mesh_builders:
            mesh = builder(
                **params,
                radial_divisions=radial_divisions,
                angular_divisions=angular_divisions,
            )
            result = solve_lame_2d(mesh, material, pressure, thickness)
            errors = compute_errors(mesh, result.displacement, material, pressure, params, thickness)
            rows.append(
                {
                    "level": label,
                    "element": element_name,
                    "radial_divisions": radial_divisions,
                    "angular_divisions": angular_divisions,
                    "nodes": len(mesh.nodes),
                    "elements": len(mesh.elements),
                    "dof": 2 * len(mesh.nodes),
                    **errors,
                }
            )
            if label in {"N1", "N4"}:
                meshes_for_plot[(label, element_name)] = mesh

    write_outputs(rows)
    plot_errors(rows)
    plot_meshes(meshes_for_plot)
    print_summary(rows)


def solve_lame_2d(mesh, material: PlaneStressMaterial, pressure: float, thickness: float):
    K = assemble_stiffness(mesh, material.D, thickness=thickness)
    loads = inner_pressure_load_2d(mesh, pressure, thickness)
    prescribed: dict[int, float] = {}
    tol = 1.0e-10
    for node_id, xy in enumerate(mesh.nodes):
        x, y = xy
        if abs(y) <= tol:
            prescribed[2 * node_id + 1] = 0.0
        if abs(x) <= tol:
            prescribed[2 * node_id] = 0.0
    return solve_dirichlet(K, loads, prescribed)


def inner_pressure_load_2d(mesh, pressure: float, thickness: float, quadrature_order: int = 5) -> np.ndarray:
    loads = np.zeros(2 * len(mesh.nodes), dtype=float)
    center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float).reshape(2)
    inner_radius = float(np.min(np.linalg.norm(mesh.nodes - center, axis=1)))
    points, weights = unit_gauss(quadrature_order)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        radii = np.linalg.norm(coords - center, axis=1)
        if mesh.element_type.upper() == "ANNULAR_SECTOR_TRIG":
            geometry = AnnularSectorTrigGeometry.from_nodes(center, coords)
            if not np.isclose(geometry.inner_radius, inner_radius):
                continue
            local = np.zeros((6, 2), dtype=float)
            dL = geometry.inner_radius * geometry.angle
            for s, ws in zip(points, weights):
                theta = geometry.theta_start + geometry.angle * float(s)
                radial = np.array([math.cos(theta), math.sin(theta)], dtype=float)
                N = annular_sector_trig_shape_functions(0.0, float(s), geometry.angle)
                local += pressure * thickness * ws * dL * N[:, None] * radial
            scatter_2d_load(loads, conn, local)
        elif mesh.element_type.upper() == "ANNULAR_SECTOR":
            geometry = AnnularSectorGeometry.from_nodes(center, *coords)
            if not np.isclose(geometry.inner_radius, inner_radius):
                continue
            local = np.zeros((4, 2), dtype=float)
            dL = geometry.inner_radius * geometry.angle
            for s, ws in zip(points, weights):
                theta = geometry.theta_start + geometry.angle * float(s)
                radial = np.array([math.cos(theta), math.sin(theta)], dtype=float)
                N = annular_sector_shape_functions(0.0, float(s))
                local += pressure * thickness * ws * dL * N[:, None] * radial
            scatter_2d_load(loads, conn, local)
        elif mesh.element_type.upper() == "Q4":
            # The straight-sided Q4 model sees the inner boundary as a chord.
            if not np.allclose(radii[[0, 3]], inner_radius):
                continue
            p0 = coords[0]
            p3 = coords[3]
            tangent = p3 - p0
            length = float(np.linalg.norm(tangent))
            if length <= 0.0:
                continue
            normal = np.array([tangent[1], -tangent[0]], dtype=float) / length
            midpoint = 0.5 * (p0 + p3) - center
            if np.dot(normal, midpoint) < 0.0:
                normal *= -1.0
            local = np.zeros((4, 2), dtype=float)
            local[0] += 0.5 * pressure * thickness * length * normal
            local[3] += 0.5 * pressure * thickness * length * normal
            scatter_2d_load(loads, conn, local)
        else:
            raise ValueError(f"unsupported mesh type {mesh.element_type}")
    return loads


def compute_errors(mesh, displacement, material, pressure, params, thickness: float) -> dict[str, float]:
    center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float).reshape(2)
    points_u, weights_u = unit_gauss(4)
    points_q, weights_q = leggauss(4)
    eu_num = eu_den = 0.0
    es_num = es_den = 0.0
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        ue = displacement[element_dofs(conn, 2)]
        if mesh.element_type.upper() == "ANNULAR_SECTOR_TRIG":
            geometry = AnnularSectorTrigGeometry.from_nodes(center, coords)
            for r, wr in zip(points_u, weights_u):
                for s, ws in zip(points_u, weights_u):
                    B, detJ = annular_sector_trig_B_matrix(float(r), float(s), geometry, coords)
                    N = annular_sector_trig_shape_functions(float(r), float(s), geometry.angle)
                    xy = N @ coords
                    uh = (N @ ue.reshape(-1, 2))
                    stress = material.D @ (B @ ue)
                    weight = wr * ws * detJ * thickness
                    eu_num, eu_den, es_num, es_den = add_error_terms(
                        eu_num, eu_den, es_num, es_den, xy, uh, stress, weight, pressure, params, material
                    )
        elif mesh.element_type.upper() == "ANNULAR_SECTOR":
            geometry = AnnularSectorGeometry.from_nodes(center, *coords)
            for r, wr in zip(points_u, weights_u):
                for s, ws in zip(points_u, weights_u):
                    B, detJ = annular_sector_B_matrix(float(r), float(s), geometry)
                    N = annular_sector_shape_functions(float(r), float(s))
                    xy = annular_sector_physical_coordinates(float(r), float(s), geometry)
                    uh = (N @ ue.reshape(-1, 2))
                    stress = material.D @ (B @ ue)
                    weight = wr * ws * detJ * thickness
                    eu_num, eu_den, es_num, es_den = add_error_terms(
                        eu_num, eu_den, es_num, es_den, xy, uh, stress, weight, pressure, params, material
                    )
        elif mesh.element_type.upper() == "Q4":
            for xi, wx in zip(points_q, weights_q):
                for eta, wy in zip(points_q, weights_q):
                    B, detJ = q4_B_matrix(coords, float(xi), float(eta))
                    N = q4_shape_functions(float(xi), float(eta))
                    xy = N @ coords
                    uh = (N @ ue.reshape(-1, 2))
                    stress = material.D @ (B @ ue)
                    weight = wx * wy * detJ * thickness
                    eu_num, eu_den, es_num, es_den = add_error_terms(
                        eu_num, eu_den, es_num, es_den, xy, uh, stress, weight, pressure, params, material
                    )
        else:
            raise ValueError(mesh.element_type)

    outer_samples = sample_outer_nodes(mesh, displacement, params["outer_radius"])
    outer_exact = lame_plane_stress_displacement(
        params["outer_radius"],
        params["inner_radius"],
        params["outer_radius"],
        pressure,
        material.young_modulus,
        material.poisson_ratio,
    )
    outer_values = [value for value in outer_samples if np.isfinite(value)]
    outer_mean = float(np.mean(outer_values)) if outer_values else float("nan")
    return {
        "disp_l2_error": math.sqrt(eu_num / eu_den),
        "stress_l2_error": math.sqrt(es_num / es_den),
        "outer_u_mean": outer_mean,
        "outer_u_exact": float(outer_exact),
        "outer_u_error": abs(outer_mean - outer_exact) / abs(outer_exact),
    }


def add_error_terms(
    eu_num: float,
    eu_den: float,
    es_num: float,
    es_den: float,
    xy: np.ndarray,
    uh: np.ndarray,
    stress_cart: np.ndarray,
    weight: float,
    pressure: float,
    params: dict[str, float],
    material: PlaneStressMaterial,
) -> tuple[float, float, float, float]:
    r_vec = np.asarray(xy, dtype=float)
    radius = float(np.linalg.norm(r_vec))
    if radius <= 0.0:
        return eu_num, eu_den, es_num, es_den
    radial = r_vec / radius
    tangential = np.array([-radial[1], radial[0]], dtype=float)
    ur_h = float(np.dot(uh, radial))
    ur_exact = float(
        lame_plane_stress_displacement(
            radius,
            params["inner_radius"],
            params["outer_radius"],
            pressure,
            material.young_modulus,
            material.poisson_ratio,
        )
    )
    polar_h = cartesian_to_polar_stress(stress_cart, radial, tangential)
    polar_exact = lame_stress(radius, params["inner_radius"], params["outer_radius"], pressure)
    eu_num += weight * (ur_h - ur_exact) ** 2
    eu_den += weight * ur_exact**2
    es_num += weight * float(np.sum((polar_h - polar_exact) ** 2))
    es_den += weight * float(np.sum(polar_exact**2))
    return eu_num, eu_den, es_num, es_den


def sample_outer_nodes(mesh, displacement, outer_radius: float) -> list[float]:
    values = []
    for node_id, xy in enumerate(mesh.nodes):
        radius = float(np.linalg.norm(xy))
        if abs(radius - outer_radius) <= 1.0e-9:
            radial = xy / radius
            u = displacement[2 * node_id : 2 * node_id + 2]
            values.append(float(np.dot(u, radial)))
    return values


def lame_constants(inner_radius: float, outer_radius: float, pressure_inner: float, pressure_outer: float = 0.0):
    denom = outer_radius * outer_radius - inner_radius * inner_radius
    A = (pressure_inner * inner_radius**2 - pressure_outer * outer_radius**2) / denom
    B = (inner_radius**2 * outer_radius**2 * (pressure_inner - pressure_outer)) / denom
    return A, B


def lame_stress(radius: float, inner_radius: float, outer_radius: float, pressure_inner: float) -> np.ndarray:
    A, B = lame_constants(inner_radius, outer_radius, pressure_inner)
    sigma_r = A - B / radius**2
    sigma_t = A + B / radius**2
    return np.array([sigma_r, sigma_t], dtype=float)


def lame_plane_stress_displacement(
    radius: float | np.ndarray,
    inner_radius: float,
    outer_radius: float,
    pressure_inner: float,
    young_modulus: float,
    poisson_ratio: float,
    pressure_outer: float = 0.0,
) -> np.ndarray:
    A, B = lame_constants(inner_radius, outer_radius, pressure_inner, pressure_outer)
    r = np.asarray(radius, dtype=float)
    return ((1.0 - poisson_ratio) * A * r + (1.0 + poisson_ratio) * B / r) / young_modulus


def cartesian_to_polar_stress(stress: np.ndarray, radial: np.ndarray, tangential: np.ndarray) -> np.ndarray:
    sigma = np.array([[stress[0], stress[2]], [stress[2], stress[1]]], dtype=float)
    sigma_r = float(radial @ sigma @ radial)
    sigma_t = float(tangential @ sigma @ tangential)
    return np.array([sigma_r, sigma_t], dtype=float)


def q4_shape_functions(xi: float, eta: float) -> np.ndarray:
    return 0.25 * np.array(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ],
        dtype=float,
    )


def unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def scatter_2d_load(loads: np.ndarray, conn: np.ndarray, local: np.ndarray) -> None:
    for local_id, node_id in enumerate(conn):
        i = int(node_id)
        loads[2 * i : 2 * i + 2] += local[local_id]


def write_outputs(rows: list[dict[str, float | int | str]]) -> None:
    csv_path = OUT / "lame_2d_cylinder_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tex_path = OUT / "lame_2d_cylinder_results_table.tex"
    selected = [row for row in rows if row["level"] in {"N1", "N4", "N16"}]
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        r"Level & Element & DOF & $e_u$ & $e_\sigma$ & $e_{u_o}$ \\",
        r"\hline",
    ]
    for row in selected:
        lines.append(
            f"{row['level']} & {row['element']} & {int(row['dof'])} & "
            f"{row['disp_l2_error']:.3e} & {row['stress_l2_error']:.3e} & "
            f"{row['outer_u_error']:.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    tex_path.write_text("\n".join(lines), encoding="utf-8")


def plot_errors(rows: list[dict[str, float | int | str]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), constrained_layout=True)
    styles = {
        "AS6": ("#1f77b4", "o"),
        "curved4": ("#2ca02c", "s"),
        "Q4 chordal": ("#d62728", "^"),
    }
    for element, (color, marker) in styles.items():
        subset = [row for row in rows if row["element"] == element]
        dof = [row["dof"] for row in subset]
        axes[0].loglog(dof, [row["disp_l2_error"] for row in subset], marker=marker, color=color, label=element)
        axes[1].loglog(dof, [row["stress_l2_error"] for row in subset], marker=marker, color=color, label=element)
    axes[0].set_xlabel("DOF")
    axes[0].set_ylabel(r"$e_u$")
    axes[0].set_title("radial displacement")
    axes[1].set_xlabel("DOF")
    axes[1].set_ylabel(r"$e_\sigma$")
    axes[1].set_title("radial/hoop stress")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "lame_2d_cylinder_errors.pdf", bbox_inches="tight")
    fig.savefig(OUT / "lame_2d_cylinder_errors.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_meshes(meshes: dict[tuple[str, str], object]) -> None:
    order = [("N1", "AS6"), ("N1", "Q4 chordal"), ("N4", "AS6"), ("N4", "Q4 chordal")]
    fig, axes = plt.subplots(2, 2, figsize=(5.8, 5.4), constrained_layout=True)
    for ax, key in zip(axes.flat, order):
        draw_mesh(ax, meshes[key], f"{key[0]} {key[1]}")
    fig.savefig(OUT / "lame_2d_cylinder_meshes.pdf", bbox_inches="tight")
    fig.savefig(OUT / "lame_2d_cylinder_meshes.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def draw_mesh(ax, mesh, title: str) -> None:
    segments = []
    polys = []
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        if mesh.element_type.upper() == "ANNULAR_SECTOR_TRIG":
            center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float)
            geometry = AnnularSectorTrigGeometry.from_nodes(center, coords)
            poly = np.vstack(
                [
                    arc_points(geometry.inner_radius, geometry.theta_start, geometry.theta_end),
                    arc_points(geometry.outer_radius, geometry.theta_end, geometry.theta_start),
                ]
            )
        elif mesh.element_type.upper() == "Q4":
            poly = coords[[0, 1, 2, 3]]
        else:
            center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float)
            geometry = AnnularSectorGeometry.from_nodes(center, *coords)
            poly = np.vstack(
                [
                    arc_points(geometry.inner_radius, geometry.theta_start, geometry.theta_end),
                    arc_points(geometry.outer_radius, geometry.theta_end, geometry.theta_start),
                ]
            )
        polys.append(poly)
        closed = np.vstack([poly, poly[0]])
        segments.extend([closed[[i, i + 1]] for i in range(len(closed) - 1)])
    ax.add_collection(PolyCollection(polys, facecolors="#eef6ff", edgecolors="none"))
    ax.add_collection(LineCollection(segments, colors="#4a4a4a", linewidths=0.55))
    ax.set_aspect("equal")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def arc_points(radius: float, theta0: float, theta1: float, n: int = 40) -> np.ndarray:
    theta = np.linspace(theta0, theta1, n)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])


def print_summary(rows: list[dict[str, float | int | str]]) -> None:
    print("2D Lame thick-cylinder benchmark, quarter annulus, plane stress")
    print("ri=0.5, ro=1.0, p_i=1 MPa, E=210 GPa, nu=0.30")
    print("level element       dof      e_u        e_sigma    outer_u_error")
    for row in rows:
        if row["level"] in {"N1", "N4", "N16"}:
            print(
                f"{row['level']:<5} {row['element']:<11} {int(row['dof']):>6d} "
                f"{row['disp_l2_error']:>10.3e} {row['stress_l2_error']:>10.3e} "
                f"{row['outer_u_error']:>10.3e}"
            )


if __name__ == "__main__":
    main()
