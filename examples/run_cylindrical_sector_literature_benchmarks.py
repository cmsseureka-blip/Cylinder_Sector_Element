from __future__ import annotations

import csv
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    Mesh,
    SolidMaterial,
    annular_sector_solid_mesh,
    assemble_stiffness,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
    solve_dirichlet,
)

OUT = ROOT / "output" / "cylindrical_sector_literature_benchmarks"
ADDITIONAL_OUT = ROOT / "output" / "cylindrical_sector_additional_benchmarks"


@dataclass(frozen=True)
class LinearSolution:
    mesh: Mesh
    displacement: np.ndarray
    loads: np.ndarray
    energy: float

    @property
    def dof(self) -> int:
        return int(self.mesh.dofs_per_node * len(self.mesh.nodes))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    curved_rows = run_curved_beam_benchmark()
    pinched_rows, pinched_info = run_pinched_cylinder_benchmark()
    write_source_notes(pinched_info)
    write_scordelis_lo_feasibility_note()
    copy_secondary_assessment_outputs()
    write_summary(curved_rows, pinched_rows, pinched_info)


def run_curved_beam_benchmark() -> list[dict]:
    params = {
        "inner_radius": 4.12,
        "outer_radius": 4.32,
        "height": 0.10,
        "radial_divisions": 1,
        "axial_divisions": 1,
        "theta_start": 0.0,
        "theta_end": 0.5 * np.pi,
        "z_bottom": -0.05,
    }
    material = SolidMaterial(young_modulus=1.0e7, poisson_ratio=0.25)
    cases = [
        ("in_plane", np.array([0.0, 1.0, 0.0]), 0.08734, "UY"),
        ("out_of_plane", np.array([0.0, 0.0, 1.0]), 0.5022, "UZ"),
    ]
    angular_cases = [3, 6, 12, 24]

    rows: list[dict] = []
    selected: dict[tuple[str, str], LinearSolution] = {}
    for load_case, direction, reference, component in cases:
        for angular_divisions in angular_cases:
            for element, factory in element_factories():
                mesh = factory(**params, angular_divisions=angular_divisions)
                loads = end_face_resultant_load(mesh, "theta_end", direction, resultant=1.0)
                solution = solve_linear(mesh, material, loads, clamp_face(mesh, "theta_start"))
                tip_displacement = average_face_displacement(solution, "theta_end", direction)
                rows.append(
                    {
                        "benchmark": "curved_cantilever_beam",
                        "load_case": load_case,
                        "element": element,
                        "angular_divisions": angular_divisions,
                        "radial_divisions": params["radial_divisions"],
                        "thickness_divisions": params["axial_divisions"],
                        "nodes": len(mesh.nodes),
                        "elements": len(mesh.elements),
                        "dof": solution.dof,
                        "tip_component": component,
                        "tip_displacement": tip_displacement,
                        "reference_tip_displacement": reference,
                        "normalized_tip_displacement": tip_displacement / reference,
                        "relative_tip_displacement_error": abs(tip_displacement - reference) / abs(reference),
                        "strain_energy": solution.energy,
                    }
                )
                if angular_divisions == 12:
                    selected[(load_case, element)] = solution

    write_csv(OUT / "curved_beam_results.csv", rows)
    write_curved_beam_table(rows)
    save_curved_beam_model_bc(params)
    save_curved_beam_error_plot(rows)
    save_curved_beam_deformed(selected, params, "in_plane", np.array([0.0, 1.0, 0.0]))
    save_curved_beam_deformed(selected, params, "out_of_plane", np.array([0.0, 0.0, 1.0]))
    return rows


def run_pinched_cylinder_benchmark() -> tuple[list[dict], dict]:
    params = {
        "inner_radius": 298.5,
        "outer_radius": 301.5,
        "height": 600.0,
        "radial_divisions": 1,
        "theta_start": 0.0,
        "theta_end": 2.0 * np.pi,
        "z_bottom": 0.0,
    }
    material = SolidMaterial(young_modulus=3.0e6, poisson_ratio=0.30)
    published_reference = 1.8248e-5
    load_magnitude = 1.0
    case_pairs = [(4, 4), (8, 8), (16, 16)]
    reference_pair = (16, 16)
    stability_pair = (12, 12)

    reference_mesh = h20_annular_sector_solid_mesh(
        **params,
        angular_divisions=reference_pair[0],
        axial_divisions=reference_pair[1],
    )
    reference = solve_pinched_case(reference_mesh, material, load_magnitude)
    reference_disp = pinched_loaded_displacement(reference)

    stability_mesh = h20_annular_sector_solid_mesh(
        **params,
        angular_divisions=stability_pair[0],
        axial_divisions=stability_pair[1],
    )
    stability = solve_pinched_case(stability_mesh, material, load_magnitude)
    stability_disp = pinched_loaded_displacement(stability)
    info = {
        "published_reference": published_reference,
        "solid_reference_element": "H20",
        "solid_reference_angular_divisions": reference_pair[0],
        "solid_reference_axial_divisions": reference_pair[1],
        "solid_reference_dof": reference.dof,
        "solid_reference_displacement": reference_disp,
        "stability_angular_divisions": stability_pair[0],
        "stability_axial_divisions": stability_pair[1],
        "stability_dof": stability.dof,
        "stability_displacement": stability_disp,
        "stability_difference": relative_error(stability_disp, reference_disp),
    }

    rows: list[dict] = []
    selected: dict[str, LinearSolution] = {}
    for angular_divisions, axial_divisions in case_pairs:
        for element, factory in element_factories():
            if element == "H20" and (angular_divisions, axial_divisions) == reference_pair:
                solution = reference
            else:
                mesh = factory(
                    **params,
                    angular_divisions=angular_divisions,
                    axial_divisions=axial_divisions,
                )
                solution = solve_pinched_case(mesh, material, load_magnitude)
            loaded_disp = pinched_loaded_displacement(solution)
            rows.append(
                {
                    "benchmark": "pinched_cylinder_rigid_diaphragm_solid_adaptation",
                    "element": element,
                    "angular_divisions": angular_divisions,
                    "axial_divisions": axial_divisions,
                    "radial_divisions": params["radial_divisions"],
                    "nodes": len(solution.mesh.nodes),
                    "elements": len(solution.mesh.elements),
                    "dof": solution.dof,
                    "loaded_radial_displacement": loaded_disp,
                    "published_shell_reference": published_reference,
                    "normalized_to_published_reference": loaded_disp / published_reference,
                    "solid_h20_reference_displacement": reference_disp,
                    "relative_error_to_solid_h20_reference": relative_error(loaded_disp, reference_disp),
                    "strain_energy": solution.energy,
                }
            )
            if (angular_divisions, axial_divisions) == (8, 8):
                selected[element] = solution

    write_csv(OUT / "pinched_cylinder_results.csv", rows)
    write_pinched_cylinder_table(rows)
    save_pinched_cylinder_model_bc(params)
    save_pinched_cylinder_error_plot(rows)
    save_pinched_cylinder_displacement_plot(rows)
    save_pinched_cylinder_deformed_shape(selected)
    return rows, info


def element_factories():
    return (
        ("proposed", annular_sector_solid_mesh),
        ("H8", h8_annular_sector_solid_mesh),
        ("H20", h20_annular_sector_solid_mesh),
    )


def solve_linear(
    mesh: Mesh,
    material: SolidMaterial,
    loads: np.ndarray,
    prescribed: dict[int, float],
) -> LinearSolution:
    K = assemble_stiffness(mesh, material.D)
    result = solve_dirichlet(K, loads, prescribed)
    energy = 0.5 * float(result.displacement @ loads)
    return LinearSolution(mesh=mesh, displacement=result.displacement, loads=loads, energy=energy)


def clamp_face(mesh: Mesh, set_name: str) -> dict[int, float]:
    prescribed: dict[int, float] = {}
    for node_id in mesh.node_sets[set_name]:
        for dof in range(3):
            prescribed[3 * int(node_id) + dof] = 0.0
    return prescribed


def end_face_resultant_load(
    mesh: Mesh,
    set_name: str,
    direction: np.ndarray,
    resultant: float,
) -> np.ndarray:
    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    nodes = np.asarray(mesh.node_sets[set_name], dtype=int)
    unit = np.asarray(direction, dtype=float)
    unit = unit / np.linalg.norm(unit)
    nodal = resultant * unit / len(nodes)
    for node_id in nodes:
        loads[3 * int(node_id) : 3 * int(node_id) + 3] += nodal
    return loads


def average_face_displacement(solution: LinearSolution, set_name: str, direction: np.ndarray) -> float:
    nodes = np.asarray(solution.mesh.node_sets[set_name], dtype=int)
    unit = np.asarray(direction, dtype=float)
    unit = unit / np.linalg.norm(unit)
    uvw = solution.displacement.reshape((-1, 3))
    return float(np.mean(uvw[nodes] @ unit))


def solve_pinched_case(mesh: Mesh, material: SolidMaterial, load_magnitude: float) -> LinearSolution:
    loads = pinched_cylinder_load(mesh, load_magnitude)
    prescribed = rigid_diaphragm_solid_constraints(mesh)
    return solve_linear(mesh, material, loads, prescribed)


def pinched_cylinder_load(mesh: Mesh, load_magnitude: float) -> np.ndarray:
    loads = np.zeros(mesh.dofs_per_node * len(mesh.nodes), dtype=float)
    for theta, direction in ((0.0, np.array([-1.0, 0.0, 0.0])), (np.pi, np.array([1.0, 0.0, 0.0]))):
        patch = loaded_patch_nodes(mesh, theta)
        nodal = load_magnitude * direction / len(patch)
        for node_id in patch:
            loads[3 * int(node_id) : 3 * int(node_id) + 3] += nodal
    return loads


def loaded_patch_nodes(mesh: Mesh, theta_center: float) -> np.ndarray:
    center = np.asarray(mesh.metadata["center"], dtype=float)
    nodes = mesh.nodes
    radii = np.linalg.norm(nodes[:, :2] - center, axis=1)
    theta = np.arctan2(nodes[:, 1] - center[1], nodes[:, 0] - center[0])
    z = nodes[:, 2]
    angular_divisions = int(round(len(np.unique(np.round(theta, 10)))))
    dtheta = max(np.pi / max(angular_divisions, 4), np.pi / 48.0)
    dz = float(mesh.metadata["z_top"] - mesh.metadata["z_bottom"]) / 24.0
    z_mid = 0.5 * (float(mesh.metadata["z_top"]) + float(mesh.metadata["z_bottom"]))
    outer = np.isclose(radii, float(mesh.metadata["outer_radius"]))
    angle_mask = np.abs([angular_distance(float(t), theta_center) for t in theta]) <= dtheta
    z_mask = np.abs(z - z_mid) <= dz
    patch = np.nonzero(outer & angle_mask & z_mask)[0]
    if patch.size == 0:
        target = np.array(
            [
                center[0] + float(mesh.metadata["outer_radius"]) * np.cos(theta_center),
                center[1] + float(mesh.metadata["outer_radius"]) * np.sin(theta_center),
                z_mid,
            ]
        )
        patch = np.array([int(np.argmin(np.linalg.norm(nodes - target, axis=1)))], dtype=int)
    return patch.astype(int)


def pinched_loaded_displacement(solution: LinearSolution) -> float:
    patch = loaded_patch_nodes(solution.mesh, 0.0)
    uvw = solution.displacement.reshape((-1, 3))
    return float(np.mean(-uvw[patch, 0]))


def rigid_diaphragm_solid_constraints(mesh: Mesh) -> dict[int, float]:
    prescribed: dict[int, float] = {}
    for set_name in ("z_bottom", "z_top"):
        for node_id in mesh.node_sets[set_name]:
            i = int(node_id)
            prescribed[3 * i + 0] = 0.0
            prescribed[3 * i + 1] = 0.0
    anchor = int(mesh.node_sets["z_bottom"][0])
    prescribed[3 * anchor + 2] = 0.0
    return prescribed


def angular_distance(theta: float, theta_center: float) -> float:
    return (theta - theta_center + np.pi) % (2.0 * np.pi) - np.pi


def relative_error(value: float, reference: float) -> float:
    return float(abs(value - reference) / max(abs(reference), np.finfo(float).eps))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_curved_beam_table(rows: list[dict]) -> None:
    lines = [
        r"\begin{tabular}{rllll}",
        r"\hline",
        r"$N_\theta$ & Load & DOF (prop./H8/H20) & normalized $u$ (prop./H8/H20) & rel. error (prop./H8/H20) \\",
        r"\hline",
    ]
    for load_case in ("in_plane", "out_of_plane"):
        for ntheta in sorted({int(row["angular_divisions"]) for row in rows}):
            group = {
                row["element"]: row
                for row in rows
                if row["load_case"] == load_case and int(row["angular_divisions"]) == ntheta
            }
            lines.append(
                " & ".join(
                    [
                        str(ntheta),
                        load_case.replace("_", "-"),
                        triple(group, "dof", integer=True),
                        triple(group, "normalized_tip_displacement"),
                        triple(group, "relative_tip_displacement_error"),
                    ]
                )
                + r" \\"
            )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path = OUT / "curved_beam_table.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def write_pinched_cylinder_table(rows: list[dict]) -> None:
    lines = [
        r"\begin{tabular}{rllll}",
        r"\hline",
        r"$N_\theta=N_z$ & DOF (prop./H8/H20) & $u_R/u_{pub}$ (prop./H8/H20) & $e_{H20}$ (prop./H8/H20) & Energy (prop./H8/H20) \\",
        r"\hline",
    ]
    for ntheta in sorted({int(row["angular_divisions"]) for row in rows}):
        group = {
            row["element"]: row
            for row in rows
            if int(row["angular_divisions"]) == ntheta
        }
        lines.append(
            " & ".join(
                [
                    str(ntheta),
                    triple(group, "dof", integer=True),
                    triple(group, "normalized_to_published_reference"),
                    triple(group, "relative_error_to_solid_h20_reference"),
                    triple(group, "strain_energy"),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path = OUT / "pinched_cylinder_table.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def triple(group: dict[str, dict], key: str, integer: bool = False) -> str:
    values = [group[element][key] for element in ("proposed", "H8", "H20")]
    if integer:
        return "/".join(str(int(value)) for value in values)
    return "/".join(f"{float(value):.3e}" for value in values)


def save_curved_beam_model_bc(params: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 5.2), constrained_layout=True)
    ri = params["inner_radius"]
    ro = params["outer_radius"]
    theta = np.linspace(params["theta_start"], params["theta_end"], 200)
    for radius in np.linspace(ri, ro, params["radial_divisions"] + 1):
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="#4a5568", linewidth=1.0)
    for t in np.linspace(params["theta_start"], params["theta_end"], 7):
        ax.plot([ri * np.cos(t), ro * np.cos(t)], [ri * np.sin(t), ro * np.sin(t)], color="#718096", linewidth=0.7)
    ax.plot([ri, ro], [0.0, 0.0], color="#2b6cb0", linewidth=5.0, label="clamped end")
    y_mid = 0.5 * (ri + ro)
    ax.arrow(0.0, y_mid, 0.0, 0.45, color="#dd6b20", width=0.01, head_width=0.08, label="in-plane load")
    ax.scatter([0.0], [y_mid], color="#805ad5", s=60, label="out-of-plane load")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("curved cantilever beam: mesh, clamp, and tip loads")
    ax.grid(True, linewidth=0.35, alpha=0.3)
    ax.legend(fontsize=8)
    save_figure(fig, OUT / "curved_beam_model_bc")


def save_curved_beam_error_plot(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    for ax, load_case in zip(axes, ("in_plane", "out_of_plane")):
        for element, marker in (("proposed", "o"), ("H8", "s"), ("H20", "^")):
            data = [row for row in rows if row["load_case"] == load_case and row["element"] == element]
            data.sort(key=lambda row: row["dof"])
            ax.plot(
                [row["dof"] for row in data],
                [row["relative_tip_displacement_error"] for row in data],
                marker=marker,
                linewidth=2.0,
                label=element,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("total displacement DOF")
        ax.set_ylabel("relative tip displacement error")
        ax.set_title(load_case.replace("_", "-"))
        ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
        ax.legend(fontsize=8)
    fig.suptitle("curved beam benchmark: assessment trend")
    save_figure(fig, OUT / "curved_beam_error_vs_dof")


def save_curved_beam_deformed(
    solutions: dict[tuple[str, str], LinearSolution],
    params: dict,
    load_case: str,
    direction: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 5.2), constrained_layout=True)
    scale = 5.0 if load_case == "in_plane" else 0.5
    for element, color in (("proposed", "#1f77b4"), ("H8", "#ff7f0e"), ("H20", "#2ca02c")):
        solution = solutions[(load_case, element)]
        nodes = solution.mesh.nodes
        uvw = solution.displacement.reshape((-1, 3))
        mid_z = 0.5 * (float(solution.mesh.metadata["z_bottom"]) + float(solution.mesh.metadata["z_top"]))
        theta = np.arctan2(nodes[:, 1], nodes[:, 0])
        centerline = []
        for t in sorted(np.unique(np.round(theta, 10))):
            ids = np.where(np.isclose(theta, t))[0]
            point = np.mean(nodes[ids], axis=0)
            disp = np.mean(uvw[ids], axis=0)
            point[:2] += scale * disp[:2]
            point[1] += scale * disp[2] if direction[2] else 0.0
            centerline.append(point)
        centerline = np.asarray(centerline)
        ax.plot(centerline[:, 0], centerline[:, 1], marker="o", linewidth=1.8, label=element, color=color)
    theta0 = np.linspace(params["theta_start"], params["theta_end"], 120)
    rm = 0.5 * (params["inner_radius"] + params["outer_radius"])
    ax.plot(rm * np.cos(theta0), rm * np.sin(theta0), color="black", linestyle="--", linewidth=1.2, label="undeformed")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y or z-shifted view")
    ax.set_title(f"curved beam deformed centerline, {load_case.replace('_', '-')}")
    ax.grid(True, linewidth=0.35, alpha=0.3)
    ax.legend(fontsize=8)
    save_figure(fig, OUT / f"curved_beam_deformed_{load_case}")
    alias = {"in_plane": "inplane", "out_of_plane": "outofplane"}.get(load_case)
    if alias:
        for suffix in (".png", ".pdf"):
            shutil.copyfile(
                (OUT / f"curved_beam_deformed_{load_case}").with_suffix(suffix),
                (OUT / f"curved_beam_deformed_{alias}").with_suffix(suffix),
            )


def save_pinched_cylinder_model_bc(params: dict) -> None:
    fig = plt.figure(figsize=(8.0, 5.6), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    radius = 0.5 * (params["inner_radius"] + params["outer_radius"])
    theta = np.linspace(0.0, 2.0 * np.pi, 49)
    z_values = np.linspace(0.0, params["height"], 9)
    for z in z_values:
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), np.full_like(theta, z), color="#4a5568", linewidth=0.7)
    for t in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
        ax.plot([radius * np.cos(t)] * 2, [radius * np.sin(t)] * 2, [0.0, params["height"]], color="#718096", linewidth=0.5)
    z_mid = 0.5 * params["height"]
    ax.quiver(radius, 0.0, z_mid, -70.0, 0.0, 0.0, color="#dd6b20", arrow_length_ratio=0.25, linewidth=2.0)
    ax.quiver(-radius, 0.0, z_mid, 70.0, 0.0, 0.0, color="#dd6b20", arrow_length_ratio=0.25, linewidth=2.0)
    for z in (0.0, params["height"]):
        xx, yy = np.meshgrid(radius * np.cos(theta), radius * np.sin(theta))
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), np.full_like(theta, z), color="#2b6cb0", linewidth=2.2)
    ax.text(radius, 0.0, z_mid + 70.0, "opposite radial loads", color="#dd6b20")
    ax.text(0.0, -radius, 0.0, "rigid diaphragm adaptation", color="#2b6cb0")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("pinched cylinder: full solid adaptation")
    ax.view_init(elev=22, azim=-46)
    ax.set_box_aspect((1.0, 1.0, 1.35))
    save_figure(fig, OUT / "pinched_cylinder_model_bc")


def save_pinched_cylinder_error_plot(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.2), constrained_layout=True)
    for element, marker in (("proposed", "o"), ("H8", "s"), ("H20", "^")):
        data = [row for row in rows if row["element"] == element and row["relative_error_to_solid_h20_reference"] > 0.0]
        data.sort(key=lambda row: row["dof"])
        ax.plot(
            [row["dof"] for row in data],
            [row["relative_error_to_solid_h20_reference"] for row in data],
            marker=marker,
            linewidth=2.0,
            label=element,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total displacement DOF")
    ax.set_ylabel("relative error to solid H20 reference")
    ax.set_title("pinched cylinder solid adaptation: assessment trend")
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax.legend(fontsize=8)
    save_figure(fig, OUT / "pinched_cylinder_error_vs_dof")


def save_pinched_cylinder_displacement_plot(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.2), constrained_layout=True)
    for element, marker in (("proposed", "o"), ("H8", "s"), ("H20", "^")):
        data = [row for row in rows if row["element"] == element]
        data.sort(key=lambda row: row["dof"])
        ax.plot(
            [row["dof"] for row in data],
            [row["normalized_to_published_reference"] for row in data],
            marker=marker,
            linewidth=2.0,
            label=element,
        )
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="published shell reference")
    ax.set_xscale("log")
    ax.set_xlabel("total displacement DOF")
    ax.set_ylabel("loaded displacement / published shell reference")
    ax.set_title("pinched cylinder loaded-point displacement")
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax.legend(fontsize=8)
    save_figure(fig, OUT / "pinched_cylinder_displacement_vs_dof")


def save_pinched_cylinder_deformed_shape(solutions: dict[str, LinearSolution]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), constrained_layout=True)
    for ax, (element, solution) in zip(axes, solutions.items()):
        nodes = solution.mesh.nodes
        uvw = solution.displacement.reshape((-1, 3))
        mid = np.isclose(nodes[:, 2], 0.5 * (solution.mesh.metadata["z_top"] + solution.mesh.metadata["z_bottom"]))
        xy = nodes[mid, :2]
        disp = uvw[mid, :2]
        scale = 2.0e6
        deformed = xy + scale * disp
        ax.plot(xy[:, 0], xy[:, 1], ".", color="#cbd5e0", markersize=2.0)
        ax.plot(deformed[:, 0], deformed[:, 1], ".", color="#1f77b4", markersize=3.0)
        ax.set_aspect("equal")
        ax.set_title(element)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle("pinched cylinder mid-section deformation, scaled")
    save_figure(fig, OUT / "pinched_cylinder_deformed_shape")


def save_figure(fig, path_without_suffix: Path) -> None:
    png = path_without_suffix.with_suffix(".png")
    pdf = path_without_suffix.with_suffix(".pdf")
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"saved: {png}")
    print(f"saved: {pdf}")


def write_source_notes(pinched_info: dict) -> None:
    text = f"""# Benchmark Source Notes

These notes document the literature benchmark values used by
`examples/run_cylindrical_sector_literature_benchmarks.py`.

## Curved Cantilever Beam

- Source: MacNeal and Harder, "A proposed standard set of problems to test finite element accuracy", Finite Elements in Analysis and Design, 1985.
- Cross-checks used during preparation: Altair OptiStruct verification OS-V:0710 and NASA-CR-192816 list the same common values.
- Geometry used here: quarter circular beam, inner radius 4.12, outer radius 4.32, depth 0.10, arc angle 90 degrees.
- Material: E = 1.0e7, nu = 0.25.
- Loads: unit resultant force at the free end, distributed equally over free-end solid nodes.
- Boundary conditions: all translational DOFs fixed on the clamped end face.
- Reference quantities: in-plane UY = 0.08734, out-of-plane UZ = 0.5022.
- Implementation status: solid-discretized adaptation using the current annular sector solid meshes. Values are common published verification values, but final manuscript should cite the primary MacNeal-Harder paper.

## Pinched Cylinder with Rigid End Diaphragms

- Literature context: classical pinched cylinder shell benchmark with rigid end diaphragms.
- Cross-checks used during preparation: ENERCALC D-03 and COSMOSWorks verification documentation list L = 600, R = 300, t = 3, E = 3.0e6, nu = 0.3, P = 1, and radial displacement about 1.8248e-5.
- Geometry used here: full annular solid cylinder with midsurface radius 300, thickness 3, length 600.
- Material: E = 3.0e6, nu = 0.3.
- Loads: two opposite inward radial resultant loads, P = 1 at each loaded patch, distributed over a small outer-surface patch around mid-length.
- Boundary conditions: solid adaptation of rigid end diaphragms. At both circular ends, x and y translations are fixed so that end-section motion is axial only; one axial DOF is fixed to remove rigid axial translation.
- Published shell reference: 1.8248e-5. This is used only for context because the present model is a solid-discretized adaptation.
- Solid reference used for quantitative comparison: H20, Ntheta = {pinched_info['solid_reference_angular_divisions']}, Nz = {pinched_info['solid_reference_axial_divisions']}, DOF = {pinched_info['solid_reference_dof']}, loaded displacement = {pinched_info['solid_reference_displacement']:.6e}.
- H20 stability check: Ntheta = {pinched_info['stability_angular_divisions']}, Nz = {pinched_info['stability_axial_divisions']}, DOF = {pinched_info['stability_dof']}, relative loaded-displacement difference = {pinched_info['stability_difference']:.3e}.
- Implementation status: solid adaptation. The diaphragm condition is not a shell rotational constraint and the point load is regularized over a small solid-surface patch.

## Scordelis-Lo Roof

- Source context: classical shell obstacle-course benchmark.
- Feasibility status: not included as a production benchmark here. The current cylindrical sector solid mesh can represent an annular cylindrical roof segment, but the benchmark is thin-shell dominated and requires careful shell-type boundary/loading interpretation. A forced low-order solid version would likely be dominated by thickness locking and would be difficult to compare directly with published shell references.
"""
    path = OUT / "BENCHMARK_SOURCE_NOTES.md"
    path.write_text(text, encoding="utf-8")
    print(f"saved: {path}")


def write_scordelis_lo_feasibility_note() -> None:
    text = """# Scordelis-Lo Roof Feasibility Note

The current formulation can generate an open annular cylindrical sector solid, so the geometry is possible.
However, the Scordelis-Lo roof is a thin shell benchmark with gravity loading, edge diaphragm behavior, and a
published shell-reference displacement. A low-order solid adaptation would require several through-thickness
elements or enhanced strain technology to avoid making the assessment mostly a locking study. Because the
present work explicitly does not introduce assumed strain, EAS, shell kinematics, or rotation-complete
corrections, the Scordelis-Lo roof is not included as a main benchmark in this version.
"""
    path = OUT / "SCORDELIS_LO_FEASIBILITY.md"
    path.write_text(text, encoding="utf-8")
    print(f"saved: {path}")


def copy_secondary_assessment_outputs() -> None:
    mapping = {
        "finite_length_end_effect_benchmark_results.csv": "finite_length_end_effect_results.csv",
        "partial_pressure_benchmark_results.csv": "pressure_patch_assessment_results.csv",
        "finite_length_mesh_bc_load.png": "finite_length_mesh_bc_load.png",
        "finite_length_mesh_bc_load.pdf": "finite_length_mesh_bc_load.pdf",
        "finite_length_error_vs_dof.png": "finite_length_error_vs_dof.png",
        "finite_length_error_vs_dof.pdf": "finite_length_error_vs_dof.pdf",
        "finite_length_ur_vs_z.png": "finite_length_ur_vs_z.png",
        "finite_length_ur_vs_z.pdf": "finite_length_ur_vs_z.pdf",
        "finite_length_stress_contour.png": "finite_length_stress_contour.png",
        "finite_length_stress_contour.pdf": "finite_length_stress_contour.pdf",
        "partial_pressure_mesh_bc_load.png": "pressure_patch_assessment_mesh_bc_load.png",
        "partial_pressure_mesh_bc_load.pdf": "pressure_patch_assessment_mesh_bc_load.pdf",
        "partial_pressure_error_vs_dof.png": "pressure_patch_assessment_error_vs_dof.png",
        "partial_pressure_error_vs_dof.pdf": "pressure_patch_assessment_error_vs_dof.pdf",
        "partial_pressure_radial_displacement_contour.png": "pressure_patch_assessment_radial_displacement_contour.png",
        "partial_pressure_radial_displacement_contour.pdf": "pressure_patch_assessment_radial_displacement_contour.pdf",
        "partial_pressure_stress_contour.png": "pressure_patch_assessment_stress_contour.png",
        "partial_pressure_stress_contour.pdf": "pressure_patch_assessment_stress_contour.pdf",
    }
    for src_name, dst_name in mapping.items():
        src = ADDITIONAL_OUT / src_name
        dst = OUT / dst_name
        if src.exists():
            shutil.copyfile(src, dst)
            print(f"saved: {dst}")


def write_summary(curved_rows: list[dict], pinched_rows: list[dict], pinched_info: dict) -> None:
    def final_row(rows: list[dict], element: str, load_case: str | None = None) -> dict:
        candidates = [row for row in rows if row["element"] == element]
        if load_case is not None:
            candidates = [row for row in candidates if row.get("load_case") == load_case]
        return max(candidates, key=lambda row: int(row["dof"]))

    lines = [
        "# Literature Benchmark Summary",
        "",
        "## Curved beam",
    ]
    for load_case in ("in_plane", "out_of_plane"):
        lines.append(f"- {load_case}:")
        for element in ("proposed", "H8", "H20"):
            row = final_row(curved_rows, element, load_case)
            lines.append(
                f"  - {element}: DOF {row['dof']}, normalized displacement "
                f"{row['normalized_tip_displacement']:.6e}, relative error "
                f"{row['relative_tip_displacement_error']:.3e}"
            )
    lines.extend(
        [
            "",
            "## Pinched cylinder",
            f"- Published shell reference used for context: {pinched_info['published_reference']:.6e}.",
            f"- Fine H20 solid reference displacement: {pinched_info['solid_reference_displacement']:.6e}.",
            f"- H20 stability difference: {pinched_info['stability_difference']:.3e}.",
        ]
    )
    for element in ("proposed", "H8", "H20"):
        row = final_row(pinched_rows, element)
        lines.append(
            f"- {element}: DOF {row['dof']}, normalized to published reference "
            f"{row['normalized_to_published_reference']:.6e}, relative error to solid H20 "
            f"{row['relative_error_to_solid_h20_reference']:.3e}"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "- The curved beam and pinched cylinder are assessment benchmarks, not theoretical convergence proofs.",
            "- H20 remains the strongest displacement reference.",
            "- Results should be interpreted with the known rotation/patch-test limitation of the proposed formulation in mind.",
        ]
    )
    path = OUT / "benchmark_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
