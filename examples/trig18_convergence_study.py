from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from compare_lame_pressure_solid import plane_strain_quarter_constraints  # noqa: E402
from figure_style import ELEMENT_STYLES, apply_journal_style, format_log_axes, save_figure  # noqa: E402
from plate_element import (  # noqa: E402
    AnnularSectorSolidGeometry,
    AnnularSectorTrig18SolidGeometry,
    AnnularSectorTrigSolidGeometry,
    SolidMaterial,
    annular_sector_solid_B_matrix,
    annular_sector_solid_physical_coordinates,
    annular_sector_trig18_solid_B_matrix,
    annular_sector_trig18_solid_mesh,
    annular_sector_trig18_solid_shape_functions,
    annular_sector_trig_solid_B_matrix,
    annular_sector_trig_solid_mesh,
    annular_sector_trig_solid_shape_functions,
    assemble_stiffness,
    element_results,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
    h20_shape_functions,
    inner_cylindrical_pressure_load,
    lame_plane_strain_displacement,
    lame_plane_strain_stress,
    solve_dirichlet,
    von_mises_3d,
)
from plate_element.hexahedron import h8_B_matrix, h20_B_matrix  # noqa: E402


OUT_DIR = ROOT / "output" / "trig18_convergence"
PRESSURE = 5.0e6
BASE = {
    "inner_radius": 0.5,
    "outer_radius": 1.0,
    "height": 0.25,
    "axial_divisions": 1,
    "theta_start": 0.0,
    "theta_end": 0.5 * np.pi,
}

MeshFactory = Callable[..., object]


def main() -> None:
    apply_journal_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    radial_rows = run_radial_refinement(material)
    angular_rows = run_angular_comparison(material)
    coupled_rows = run_coupled_refinement(material)

    write_csv(radial_rows, OUT_DIR / "trig18_radial_refinement.csv")
    write_csv(angular_rows, OUT_DIR / "trig18_angular_comparison.csv")
    write_csv(coupled_rows, OUT_DIR / "trig18_coupled_refinement.csv")
    write_norm_table(angular_rows, OUT_DIR / "trig18_lame_norm_table.tex")
    write_radial_slope_table(radial_rows, OUT_DIR / "trig18_radial_slope_table.tex")

    save_radial_refinement_plot(radial_rows)
    save_comparison_plot(angular_rows, OUT_DIR / "trig18_lame_comparison", "Angular refinement, matched radial node lines")
    save_comparison_plot(coupled_rows, OUT_DIR / "trig18_coupled_refinement", "Coupled radial-angular refinement")
    print_summary("Radial refinement", radial_rows)
    print_summary("Angular comparison", angular_rows)
    print_summary("Coupled refinement", coupled_rows)


def element_cases() -> tuple[tuple[str, MeshFactory], ...]:
    return (
        ("trig12", annular_sector_trig_solid_mesh),
        ("trig18", annular_sector_trig18_solid_mesh),
        ("H8", h8_annular_sector_solid_mesh),
        ("H20", h20_annular_sector_solid_mesh),
    )


def run_radial_refinement(material: SolidMaterial) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for radial_node_lines in (3, 5, 9, 17, 25):
        for element, factory in (("trig12", annular_sector_trig_solid_mesh), ("trig18", annular_sector_trig18_solid_mesh)):
            radial_divisions = radial_divisions_from_node_lines(element, radial_node_lines)
            mesh = factory(**BASE, radial_divisions=radial_divisions, angular_divisions=1)
            metrics = solve_lame_metrics(mesh, material)
            rows.append(
                {
                    "study": "radial",
                    "element": element,
                    "radial_node_lines": radial_node_lines,
                    "radial_divisions": radial_divisions,
                    "angular_divisions": 1,
                    "dof": mesh.dofs_per_node * len(mesh.nodes),
                    "elements": len(mesh.elements),
                    **metrics,
                }
            )
    return rows


def run_angular_comparison(material: SolidMaterial) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    radial_node_lines = 13
    for angular_divisions in (1, 2, 4, 8, 16):
        for element, factory in element_cases():
            radial_divisions = radial_divisions_from_node_lines(element, radial_node_lines)
            mesh = factory(**BASE, radial_divisions=radial_divisions, angular_divisions=angular_divisions)
            metrics = solve_lame_metrics(mesh, material)
            rows.append(
                {
                    "study": "angular",
                    "element": element,
                    "radial_node_lines": radial_node_lines,
                    "radial_divisions": radial_divisions,
                    "angular_divisions": angular_divisions,
                    "dof": mesh.dofs_per_node * len(mesh.nodes),
                    "elements": len(mesh.elements),
                    **metrics,
                }
            )
    return rows


def run_coupled_refinement(material: SolidMaterial) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for angular_divisions, radial_node_lines in ((1, 3), (2, 5), (4, 9), (8, 17)):
        for element, factory in element_cases():
            radial_divisions = radial_divisions_from_node_lines(element, radial_node_lines)
            mesh = factory(**BASE, radial_divisions=radial_divisions, angular_divisions=angular_divisions)
            metrics = solve_lame_metrics(mesh, material)
            rows.append(
                {
                    "study": "coupled",
                    "element": element,
                    "radial_node_lines": radial_node_lines,
                    "radial_divisions": radial_divisions,
                    "angular_divisions": angular_divisions,
                    "dof": mesh.dofs_per_node * len(mesh.nodes),
                    "elements": len(mesh.elements),
                    **metrics,
                }
            )
    return rows


def radial_divisions_from_node_lines(element: str, radial_node_lines: int) -> int:
    if element in {"trig18", "H20"}:
        if radial_node_lines % 2 != 1:
            raise ValueError("quadratic radial elements require an odd number of radial node lines")
        return max(1, (radial_node_lines - 1) // 2)
    return max(1, radial_node_lines - 1)


def solve_lame_metrics(mesh, material: SolidMaterial) -> dict[str, float]:
    K = assemble_stiffness(mesh, material.D)
    loads = inner_cylindrical_pressure_load(mesh, PRESSURE)
    result = solve_dirichlet(K, loads, plane_strain_quarter_constraints(mesh))
    displacement = result.displacement.reshape((-1, 3))

    center = np.asarray(mesh.metadata["center"], dtype=float)
    rel = mesh.nodes[:, :2] - center
    radii = np.linalg.norm(rel, axis=1)
    radial_dirs = np.zeros_like(displacement)
    radial_dirs[:, :2] = rel / radii[:, None]
    radial_u = np.sum(displacement * radial_dirs, axis=1)
    exact_u = lame_plane_strain_displacement(
        radii,
        BASE["inner_radius"],
        BASE["outer_radius"],
        PRESSURE,
        material.young_modulus,
        material.poisson_ratio,
    )

    values = element_results(mesh, result.displacement, material.D)
    centers = element_center_coordinates(mesh)
    center_rel = centers[:, :2] - center
    center_radii = np.linalg.norm(center_rel, axis=1)
    theta = np.arctan2(center_rel[:, 1], center_rel[:, 0])
    cylindrical = cartesian_to_cylindrical_stress(values["stress"], theta)
    exact = lame_plane_strain_stress(
        center_radii,
        BASE["inner_radius"],
        BASE["outer_radius"],
        PRESSURE,
        material.poisson_ratio,
    )
    exact_cartesian = cylindrical_to_cartesian_stress(exact, theta)
    exact_vm = von_mises_3d(exact_cartesian)
    norm_errors = integrated_norm_errors(mesh, result.displacement, material)
    strain_energy = 0.5 * float(result.displacement @ (K @ result.displacement))

    return {
        "displacement_error": relative_rms(radial_u - exact_u, exact_u),
        "sigma_theta_error": relative_rms(cylindrical[:, 1] - exact[:, 1], exact[:, 1]),
        "von_mises_error": relative_rms(values["von_mises"] - exact_vm, exact_vm),
        "stress_l2_error": norm_errors["stress_l2_error"],
        "energy_norm_error": norm_errors["energy_norm_error"],
        "strain_energy": strain_energy,
    }


def integrated_norm_errors(mesh, displacement: np.ndarray, material: SolidMaterial) -> dict[str, float]:
    numerator_l2 = 0.0
    denominator_l2 = 0.0
    numerator_energy = 0.0
    denominator_energy = 0.0
    frob_weights = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    compliance = np.linalg.inv(material.D)
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    element_type = mesh.element_type.upper()

    points, weights = quadrature_rule(element_type)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        local_u = displacement[element_dof_indices(conn, mesh.dofs_per_node)]
        geometry = geometry_from_element(mesh, coords)
        for a, wa in zip(points, weights):
            for b, wb in zip(points, weights):
                for c, wc in zip(points, weights):
                    B, detJ, x = element_B_det_x(element_type, coords, geometry, float(a), float(b), float(c))
                    sigma_h = material.D @ (B @ local_u)
                    sigma_ref = exact_lame_cartesian_stress(x, center, material)
                    diff = sigma_h - sigma_ref
                    weight = float(wa * wb * wc * detJ)
                    numerator_l2 += weight * float(np.sum(frob_weights * diff * diff))
                    denominator_l2 += weight * float(np.sum(frob_weights * sigma_ref * sigma_ref))
                    numerator_energy += weight * float(diff @ compliance @ diff)
                    denominator_energy += weight * float(sigma_ref @ compliance @ sigma_ref)

    return {
        "stress_l2_error": float(np.sqrt(numerator_l2 / denominator_l2)),
        "energy_norm_error": float(np.sqrt(numerator_energy / denominator_energy)),
    }


def quadrature_rule(element_type: str) -> tuple[np.ndarray, np.ndarray]:
    if element_type in {
        "ANNULAR_SECTOR_SOLID",
        "ANNULAR_SECTOR_TRIG_SOLID",
        "ANNULAR_SECTOR_TRIG18_SOLID",
    }:
        points, weights = leggauss(5 if element_type == "ANNULAR_SECTOR_TRIG18_SOLID" else 4)
        return 0.5 * (points + 1.0), 0.5 * weights
    if element_type == "H8":
        return leggauss(3)
    if element_type == "H20":
        return leggauss(4)
    raise ValueError(f"unsupported element type: {element_type}")


def geometry_from_element(mesh, coords: np.ndarray):
    element_type = mesh.element_type.upper()
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    if element_type == "ANNULAR_SECTOR_SOLID":
        return AnnularSectorSolidGeometry.from_nodes(center, coords)
    if element_type == "ANNULAR_SECTOR_TRIG_SOLID":
        return AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
    if element_type == "ANNULAR_SECTOR_TRIG18_SOLID":
        return AnnularSectorTrig18SolidGeometry.from_nodes(center, coords)
    return None


def element_B_det_x(element_type: str, coords: np.ndarray, geometry, a: float, b: float, c: float):
    if element_type == "ANNULAR_SECTOR_SOLID":
        B, detJ = annular_sector_solid_B_matrix(a, b, c, geometry)
        x = annular_sector_solid_physical_coordinates(a, b, c, geometry)
    elif element_type == "ANNULAR_SECTOR_TRIG_SOLID":
        B, detJ = annular_sector_trig_solid_B_matrix(a, b, c, geometry, coords)
        N = annular_sector_trig_solid_shape_functions(a, b, c, geometry.angle)
        x = N @ coords
    elif element_type == "ANNULAR_SECTOR_TRIG18_SOLID":
        B, detJ = annular_sector_trig18_solid_B_matrix(a, b, c, geometry, coords)
        N = annular_sector_trig18_solid_shape_functions(a, b, c, geometry.angle)
        x = N @ coords
    elif element_type == "H8":
        B, detJ = h8_B_matrix(coords, a, b, c)
        x = h8_shape_functions(a, b, c) @ coords
    elif element_type == "H20":
        B, detJ = h20_B_matrix(coords, a, b, c)
        x = h20_shape_functions(a, b, c) @ coords
    else:
        raise ValueError(f"unsupported element type: {element_type}")
    return B, detJ, x


def h8_shape_functions(xi: float, eta: float, zeta: float) -> np.ndarray:
    signs = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    return 0.125 * (1.0 + signs[:, 0] * xi) * (1.0 + signs[:, 1] * eta) * (
        1.0 + signs[:, 2] * zeta
    )


def exact_lame_cartesian_stress(
    x: np.ndarray,
    center: np.ndarray,
    material: SolidMaterial,
) -> np.ndarray:
    rel = np.asarray(x[:2], dtype=float) - center
    radius = float(np.linalg.norm(rel))
    theta = float(np.arctan2(rel[1], rel[0]))
    cylindrical = lame_plane_strain_stress(
        np.array([radius]),
        BASE["inner_radius"],
        BASE["outer_radius"],
        PRESSURE,
        material.poisson_ratio,
    )[0]
    sr, st, sz = cylindrical
    c = np.cos(theta)
    s = np.sin(theta)
    sx = c * c * sr + s * s * st
    sy = s * s * sr + c * c * st
    txy = c * s * (sr - st)
    return np.array([sx, sy, sz, txy, 0.0, 0.0], dtype=float)


def element_center_coordinates(mesh) -> np.ndarray:
    centers = []
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        element_type = mesh.element_type.upper()
        if element_type == "ANNULAR_SECTOR_TRIG_SOLID":
            geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
            centers.append(annular_sector_trig_solid_shape_functions(0.5, 0.5, 0.5, geometry.angle) @ coords)
        elif element_type == "ANNULAR_SECTOR_TRIG18_SOLID":
            geometry = AnnularSectorTrig18SolidGeometry.from_nodes(center, coords)
            centers.append(annular_sector_trig18_solid_shape_functions(0.5, 0.5, 0.5, geometry.angle) @ coords)
        elif element_type == "H8":
            centers.append(np.mean(coords, axis=0))
        elif element_type == "H20":
            centers.append(h20_shape_functions(0.0, 0.0, 0.0) @ coords)
        else:
            raise ValueError(f"unsupported element type: {mesh.element_type}")
    return np.asarray(centers, dtype=float)


def cartesian_to_cylindrical_stress(stress: np.ndarray, theta: np.ndarray) -> np.ndarray:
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


def cylindrical_to_cartesian_stress(cylindrical: np.ndarray, theta: np.ndarray) -> np.ndarray:
    sr = cylindrical[:, 0]
    st = cylindrical[:, 1]
    sz = cylindrical[:, 2]
    c = np.cos(theta)
    s = np.sin(theta)
    sx = c * c * sr + s * s * st
    sy = s * s * sr + c * c * st
    txy = c * s * (sr - st)
    return np.stack([sx, sy, sz, txy, np.zeros_like(sz), np.zeros_like(sz)], axis=-1)


def relative_rms(error: np.ndarray, reference: np.ndarray) -> float:
    return float(np.sqrt(np.mean(error * error)) / np.max(np.abs(reference)))


def element_dof_indices(conn: np.ndarray, dofs_per_node: int) -> np.ndarray:
    dofs = np.empty(dofs_per_node * len(conn), dtype=int)
    for offset in range(dofs_per_node):
        dofs[offset::dofs_per_node] = dofs_per_node * np.asarray(conn, dtype=int) + offset
    return dofs


def save_radial_refinement_plot(rows: list[dict[str, float | int | str]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), constrained_layout=True)
    for ax, key, ylabel in (
        (axes[0], "stress_l2_error", r"$e_\sigma^{L^2}$"),
        (axes[1], "energy_norm_error", "energy-norm error"),
    ):
        for element in ("trig12", "trig18"):
            data = sorted([row for row in rows if row["element"] == element], key=lambda row: row["radial_node_lines"])
            style = style_for(element)
            ax.plot([row["radial_node_lines"] for row in data], [row[key] for row in data], **style)
        add_reference_slope(ax, rows, key, slope=-1.0 if key == "stress_l2_error" else -1.0, label="slope 1")
        add_reference_slope(ax, rows, key, slope=-2.0 if key == "stress_l2_error" else -2.0, label="slope 2")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([3, 5, 9, 17, 25])
        ax.set_xticklabels(["3", "5", "9", "17", "25"])
        ax.set_xlabel("radial node lines")
        ax.set_ylabel(ylabel)
        ax.set_title("(a) Stress L2" if key == "stress_l2_error" else "(b) Energy norm")
        ax.grid(True, which="both", linewidth=0.35, color="0.86")
    axes[0].legend(frameon=False)
    save_figure(fig, OUT_DIR / "trig18_radial_refinement")


def add_reference_slope(
    ax,
    rows: list[dict[str, float | int | str]],
    key: str,
    slope: float,
    label: str,
) -> None:
    data = sorted([row for row in rows if row["element"] == "trig12"], key=lambda row: row["radial_node_lines"])
    x0 = float(data[1]["radial_node_lines"])
    x1 = float(data[-2]["radial_node_lines"])
    y0 = float(data[1][key]) * (0.45 if slope == -1.0 else 0.18)
    y1 = y0 * (x1 / x0) ** slope
    ax.plot([x0, x1], [y0, y1], color="0.35", linestyle="--", linewidth=0.9, label=label)


def save_comparison_plot(rows: list[dict[str, float | int | str]], out_base: Path, title: str) -> None:
    metrics = [
        ("displacement_error", r"$e_u$"),
        ("stress_l2_error", r"$e_\sigma^{L^2}$"),
        ("energy_norm_error", "energy-norm error"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(8.9, 3.0), constrained_layout=True)
    for ax, (key, ylabel) in zip(axes, metrics):
        for element, _ in element_cases():
            data = sorted([row for row in rows if row["element"] == element], key=lambda row: row["dof"])
            ax.plot([row["dof"] for row in data], [row[key] for row in data], **style_for(element))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("DOF")
        ax.set_ylabel(ylabel)
        format_log_axes(ax)
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", labelsize=8)
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle(title, fontsize=11)
    save_figure(fig, out_base)


def style_for(element: str) -> dict:
    if element == "trig18":
        return {"color": "#2ca02c", "marker": "P", "label": "trig18", "linestyle": "-"}
    style = ELEMENT_STYLES[element].copy()
    if element == "trig12":
        style["label"] = "trig12"
    return style


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_norm_table(rows: list[dict], path: Path) -> None:
    selected = [
        row
        for row in rows
        if int(row["angular_divisions"]) in {1, 16}
        and str(row["element"]) in {"trig12", "trig18", "H8", "H20"}
    ]
    lines = [
        r"\begin{tabular}{r l r r r}",
        r"\hline",
        r"$N_\theta$ & Element & DOF & $e_\sigma^{L^2}$ & $e_E$ \\",
        r"\hline",
    ]
    for ntheta in (1, 16):
        for element in ("trig12", "trig18", "H8", "H20"):
            row = next(row for row in selected if int(row["angular_divisions"]) == ntheta and row["element"] == element)
            lines.append(
                f"{ntheta} & {element} & {int(row['dof'])} & "
                f"{sci(float(row['stress_l2_error']))} & {sci(float(row['energy_norm_error']))} \\\\"
            )
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


def write_radial_slope_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrr}",
        r"\hline",
        r"Element & $e_\sigma^{L^2}$ slope & $e_E$ slope \\",
        r"\hline",
    ]
    for element in ("trig12", "trig18"):
        stress_slope = observed_slope(rows, element, "stress_l2_error")
        energy_slope = observed_slope(rows, element, "energy_norm_error")
        lines.append(f"{element} & {stress_slope:.2f} & {energy_slope:.2f} \\\\")
    lines.extend([r"\hline", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


def observed_slope(rows: list[dict], element: str, key: str) -> float:
    data = sorted([row for row in rows if row["element"] == element], key=lambda row: int(row["radial_node_lines"]))
    h = np.array([1.0 / (float(row["radial_node_lines"]) - 1.0) for row in data], dtype=float)
    e = np.array([float(row[key]) for row in data], dtype=float)
    mask = e > 0.0
    slope, _ = np.polyfit(np.log(h[mask]), np.log(e[mask]), 1)
    return float(slope)


def sci(value: float) -> str:
    if value == 0.0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / 10.0**exponent
    return rf"${mantissa:.3f}\times10^{{{exponent}}}$"


def print_summary(label: str, rows: list[dict]) -> None:
    print(f"\n{label}")
    print("element nRlines Ntheta DOF eu eL2 eE")
    for row in rows:
        print(
            f"{row['element']:<7} {int(row['radial_node_lines']):>7} "
            f"{int(row['angular_divisions']):>6} {int(row['dof']):>5} "
            f"{float(row['displacement_error']):.3e} "
            f"{float(row['stress_l2_error']):.3e} "
            f"{float(row['energy_norm_error']):.3e}"
        )


if __name__ == "__main__":
    main()
