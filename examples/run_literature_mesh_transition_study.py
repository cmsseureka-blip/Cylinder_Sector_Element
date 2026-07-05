from __future__ import annotations

import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from plate_element.material import PlaneStressMaterial  # noqa: E402
from plate_element.transition import transition4c_B_matrix, transition6c_B_matrix  # noqa: E402
from run_fig16_tool_jig_comparison import (  # noqa: E402
    build_tool_jig_mesh,
    draw_mesh_pair as draw_tool_mesh_pair,
    element_polygon as tool_element_polygon,
    solve_tool_jig,
)
from run_reference_strap_plate_comparison import (  # noqa: E402
    build_strap_mesh,
    element_polygon as strap_element_polygon,
    solve_strap_case,
)

OUT = ROOT / "output" / "literature_mesh_transition_study"


@dataclass(frozen=True)
class Level:
    name: str
    n: int


TOOL_LEVELS = (
    Level("coarse", 2),
    Level("medium", 4),
    Level("fine", 8),
    Level("reference", 16),
)
STRAP_LEVELS = (
    Level("coarse", 4),
    Level("medium", 6),
    Level("fine", 9),
    Level("very_fine", 23),
    Level("reference", 50),
)

TOOL_MODES = ("all_q4", "t4", "t5", "t6", "t6r", "t4ns", "t4cns", "t6cns", "t5ns", "t6ns")
STRAP_MODES = ("all_q4", "as4_t4", "as4_t5", "as6_t6")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.30)

    tool_rows, tool_meshes = run_tool_study(material)
    strap_rows, strap_meshes = run_strap_study(material)
    tool_rows_nu0, _ = run_tool_study(PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.0))

    add_reference_errors(tool_rows, reference_selector=("tool_jig", "t6", "reference"), metrics=("strain_energy", "u_A", "v_A", "max_von_mises"))
    add_reference_errors(tool_rows_nu0, reference_selector=("tool_jig", "t6", "reference"), metrics=("strain_energy", "u_A", "v_A", "max_von_mises"))
    add_reference_errors(strap_rows, reference_selector=("strap_plate", "as6_t6", "reference"), metrics=("strain_energy", "point_p_von_mises", "max_von_mises"))

    write_csv(tool_rows, OUT / "tool_jig_transition_mesh_study.csv")
    write_csv(tool_rows_nu0, OUT / "tool_jig_transition_mesh_study_nu0.csv")
    write_csv(strap_rows, OUT / "strap_plate_transition_mesh_study.csv")
    draw_metric_curves(tool_rows, OUT / "tool_jig_energy_error", metric="err_strain_energy_ref")
    draw_metric_curves(tool_rows, OUT / "tool_jig_vA_error", metric="err_v_A_ref")
    draw_metric_curves(strap_rows, OUT / "strap_energy_error", metric="err_strain_energy_ref")
    draw_metric_curves(strap_rows, OUT / "strap_point_p_error", metric="err_point_p_von_mises_ref")
    draw_tool_fig17_style(
        {"$\\nu=0$": tool_rows_nu0, "$\\nu=0.3$": tool_rows},
        OUT / "tool_jig_fig17_style_convergence",
    )
    draw_single_fig_style_convergence(
        strap_rows,
        OUT / "strap_plate_fig20_style_convergence",
        modes=STRAP_MODES,
    )

    draw_mesh_grid(
        tool_meshes,
        TOOL_LEVELS,
        TOOL_MODES,
        tool_element_polygon,
        OUT / "tool_jig_mesh_levels_transition_modes",
        xlim=(-0.5, 25.5),
        ylim=(-0.5, 9.5),
    )
    draw_tool_corner_refinement_focus(
        tool_meshes,
        OUT / "tool_jig_sweep_q4_vs_refined_corner_transition_mesh",
        OUT / "tool_jig_refined_corner_transition_cap_detail",
    )
    draw_tool_q4_size_tradeoff_focus(
        OUT / "tool_jig_q4_size_driven_tradeoff_mesh",
        OUT / "tool_jig_q4_size_driven_tradeoff_cap_detail",
    )
    draw_tool_uniform_cut_cell_focus(
        OUT / "tool_jig_uniform_q4_cut_cell_mesh_levels",
        OUT / "tool_jig_uniform_q4_cut_cell_cap_detail",
    )
    write_tool_corner_audit(tool_meshes, tool_rows, OUT / "tool_jig_corner_refined_audit.csv")
    draw_mesh_grid(
        strap_meshes,
        STRAP_LEVELS,
        STRAP_MODES,
        strap_element_polygon,
        OUT / "strap_plate_mesh_levels_transition_modes",
        xlim=(-0.012, 0.245),
        ylim=(-0.012, 0.245),
    )
    write_latex_summary(tool_rows, OUT / "tool_jig_transition_mesh_study_table.tex")
    write_latex_summary(strap_rows, OUT / "strap_plate_transition_mesh_study_table.tex")


def run_tool_study(material: PlaneStressMaterial) -> tuple[list[dict[str, float | int | str]], dict[tuple[str, str], object]]:
    rows: list[dict[str, float | int | str]] = []
    meshes = {}
    for level in TOOL_LEVELS:
        for mode in TOOL_MODES:
            mesh = build_tool_jig_mesh(
                mode=mode,
                n_layers=level.n,
                cap_subdivisions_per_side=max(1, level.n // 2),
                x_divisions_multiplier=3,
                radial_power=1.0,
            )
            result = solve_tool_jig(mesh, material)
            meshes[(level.name, mode)] = mesh
            row = {
                "example": "tool_jig",
                "level": level.name,
                "mesh_mode": mode,
                "N": level.n,
                "nodes": int(result["nodes"]),
                "dofs": int(result["dofs"]),
                "q4_elements": int(result["q4_elements"]),
                "transition4_elements": int(result.get("transition4_elements", 0)),
                "transition4c_elements": int(result.get("transition4c_elements", 0)),
                "transition5_elements": int(result.get("transition5_elements", 0)),
                "transition6_elements": int(result.get("transition6_elements", 0)),
                "transition6c_elements": int(result.get("transition6c_elements", 0)),
                "transition6r_elements": int(result.get("transition6r_elements", 0)),
                "transition_elements": int(result["transition_elements"]),
                "u_A": float(result["u_A"]),
                "v_A": float(result["v_A"]),
                "strain_energy": float(result["strain_energy"]),
                "max_von_mises": float(result["max_von_mises"]),
                "stable_solution": int(np.isfinite(float(result["strain_energy"])) and float(result["strain_energy"]) > 0.0),
                "failure_reason": "",
            }
            rows.append(row)
            print(row)
    return rows, meshes


def run_strap_study(material: PlaneStressMaterial) -> tuple[list[dict[str, float | int | str]], dict[tuple[str, str], object]]:
    rows: list[dict[str, float | int | str]] = []
    meshes = {}
    for level in STRAP_LEVELS:
        for mode in STRAP_MODES:
            mesh = build_strap_mesh(mode, strip_divisions=level.n)
            meshes[(level.name, mode)] = mesh
            try:
                result = solve_strap_case(mesh, material)
                row = {
                    "example": "strap_plate",
                    "level": level.name,
                    "mesh_mode": mode,
                    "N": level.n,
                    "nodes": int(result["nodes"]),
                    "dofs": int(result["dofs"]),
                    "q4_elements": int(result["q4_elements"]),
                    "transition4_elements": int(result.get("transition4_elements", 0)),
                    "transition5_elements": int(result.get("transition5_elements", 0)),
                    "transition6_elements": int(result.get("transition6_elements", 0)),
                    "annular_sector4_elements": int(result.get("annular_sector4_elements", 0)),
                    "annular_sector6_elements": int(result.get("annular_sector6_elements", 0)),
                    "strain_energy": float(result["strain_energy"]),
                    "point_p_von_mises": float(result["point_p_von_mises"]),
                    "max_von_mises": float(result["max_von_mises"]),
                    "q4_max_aspect": float(result["q4_max_aspect"]),
                    "stable_solution": int(result["stable_solution"]),
                    "failure_reason": "",
                }
            except Exception as exc:
                row = failed_strap_row(mesh, level, mode, str(exc))
            rows.append(row)
            print(row)
    return rows, meshes


def failed_strap_row(mesh, level: Level, mode: str, reason: str) -> dict[str, float | int | str]:
    return {
        "example": "strap_plate",
        "level": level.name,
        "mesh_mode": mode,
        "N": level.n,
        "nodes": len(mesh.nodes),
        "dofs": 2 * len(mesh.nodes),
        "q4_elements": sum(1 for element in mesh.elements if element.kind == "Q4"),
        "transition4_elements": sum(1 for element in mesh.elements if element.kind == "T4"),
        "transition5_elements": sum(1 for element in mesh.elements if element.kind == "T5"),
        "transition6_elements": sum(1 for element in mesh.elements if element.kind == "T6"),
        "annular_sector4_elements": sum(1 for element in mesh.elements if element.kind == "AS4"),
        "annular_sector6_elements": sum(1 for element in mesh.elements if element.kind == "AS6"),
        "strain_energy": float("nan"),
        "point_p_von_mises": float("nan"),
        "max_von_mises": float("nan"),
        "q4_max_aspect": float("nan"),
        "stable_solution": 0,
        "failure_reason": reason,
    }


def add_reference_errors(
    rows: list[dict[str, float | int | str]],
    *,
    reference_selector: tuple[str, str, str],
    metrics: tuple[str, ...],
) -> None:
    example, mode, level = reference_selector
    reference = next(row for row in rows if row["example"] == example and row["mesh_mode"] == mode and row["level"] == level)
    for row in rows:
        for metric in metrics:
            ref = abs(float(reference[metric]))
            value = abs(float(row[metric]))
            row[f"err_{metric}_ref"] = abs(value - ref) / ref if ref > 0.0 else float("nan")


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def draw_metric_curves(rows: list[dict[str, float | int | str]], stem: Path, *, metric: str) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    modes = sorted({str(row["mesh_mode"]) for row in rows})
    markers = {"all_q4": "o", "t4": "v", "t5": "^", "t6": "s", "t6r": "D", "as4_t4": "v", "as4_t5": "^", "as6_t6": "s"}
    for mode in modes:
        selected = [
            row
            for row in rows
            if row["mesh_mode"] == mode and row["level"] != "reference" and int(row.get("stable_solution", 1)) == 1
        ]
        if not selected:
            continue
        selected.sort(key=lambda row: int(row["N"]))
        h = np.asarray([1.0 / float(row["N"]) for row in selected])
        values = np.asarray([float(row[metric]) for row in selected])
        ax.loglog(h, values, marker=markers.get(mode, "o"), label=mode.replace("_", "-"))
    ax.set_xlabel(r"$h=1/N$")
    ax.set_ylabel(metric.replace("_", " "))
    ax.grid(True, which="both", color="#dddddd", linewidth=0.6)
    ax.legend(fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_tool_fig17_style(
    panel_rows: dict[str, list[dict[str, float | int | str]]],
    stem: Path,
) -> None:
    fig, axes = plt.subplots(1, len(panel_rows), figsize=(6.6, 4.6), constrained_layout=True)
    if len(panel_rows) == 1:
        axes = np.asarray([axes])
    for ax, (title, rows) in zip(axes, panel_rows.items()):
        draw_log_error_panel(ax, rows, TOOL_MODES)
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel(r"$\log E_e$")
    for ax in axes:
        ax.set_xlabel(r"$\log h$")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.02, 0.38), frameon=False, fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_single_fig_style_convergence(
    rows: list[dict[str, float | int | str]],
    stem: Path,
    *,
    modes: tuple[str, ...],
) -> None:
    fig, ax = plt.subplots(figsize=(3.2, 4.6), constrained_layout=True)
    draw_log_error_panel(ax, rows, modes)
    ax.set_xlabel(r"$\log h$")
    ax.set_ylabel(r"$\log E_e$")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_log_error_panel(
    ax,
    rows: list[dict[str, float | int | str]],
    modes: tuple[str, ...],
) -> None:
    styles = {
        "all_q4": {"label": "Q4", "marker": "x", "color": "#111111"},
        "t4": {"label": "T4", "marker": "v", "color": "#d97706"},
        "t5": {"label": "T5", "marker": "^", "color": "#2ca02c"},
        "t6": {"label": "T6", "marker": "s", "color": "#1f77b4"},
        "t6r": {"label": "T6R", "marker": "D", "color": "#9467bd"},
        "t4ns": {"label": "T4NS", "marker": "h", "color": "#bcbd22"},
        "t4cns": {"label": "T4CNS", "marker": "p", "color": "#e377c2"},
        "t6cns": {"label": "T6CNS", "marker": "X", "color": "#7f7f7f"},
        "t5ns": {"label": "T5NS", "marker": "*", "color": "#8c564b"},
        "t6ns": {"label": "T6NS", "marker": "P", "color": "#17becf"},
        "as4_t4": {"label": "AS4/T4", "marker": "v", "color": "#d97706"},
        "as4_t5": {"label": "AS4/T5", "marker": "^", "color": "#2ca02c"},
        "as6_t6": {"label": "AS6/T6", "marker": "s", "color": "#1f77b4"},
    }
    plotted_x: list[float] = []
    plotted_y: list[float] = []
    for mode in modes:
        selected = [
            row
            for row in rows
            if row["mesh_mode"] == mode
            and row["level"] != "reference"
            and int(row.get("stable_solution", 1)) == 1
            and np.isfinite(float(row["err_strain_energy_ref"]))
            and float(row["err_strain_energy_ref"]) > 0.0
        ]
        if not selected:
            continue
        selected.sort(key=lambda row: float(row["N"]), reverse=True)
        x = np.asarray([np.log10(1.0 / float(row["N"])) for row in selected], dtype=float)
        y = np.asarray([np.log10(float(row["err_strain_energy_ref"])) for row in selected], dtype=float)
        style = styles.get(mode, {"label": mode.replace("_", "-"), "marker": "o", "color": "#555555"})
        ax.plot(
            x,
            y,
            color=style["color"],
            marker=style["marker"],
            markersize=4.5,
            linewidth=1.2,
            markerfacecolor="none",
            label=style["label"],
        )
        plotted_x.extend(x.tolist())
        plotted_y.extend(y.tolist())
    if plotted_x and plotted_y:
        xmin = min(plotted_x)
        xmax = max(plotted_x)
        ymax = max(plotted_y)
        xguide = np.array([xmin + 0.04 * (xmax - xmin), xmax - 0.04 * (xmax - xmin)])
        yguide = ymax - 0.15 + 2.0 * (xguide - xguide[-1])
        ax.plot(xguide, yguide, color="#777777", linewidth=1.2)
        ax.set_xlim(xmin - 0.12 * (xmax - xmin), xmax + 0.12 * (xmax - xmin))
        ax.set_ylim(min(plotted_y) - 0.35, max(0.05, ymax + 0.25))
    ax.grid(False)
    ax.tick_params(direction="in", top=True, right=True, labelsize=8)
    ax.set_box_aspect(1.7)


def draw_mesh_grid(
    meshes: dict[tuple[str, str], object],
    levels: tuple[Level, ...],
    modes: tuple[str, ...],
    polygon_func,
    stem: Path,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    fig, axes = plt.subplots(len(levels), len(modes), figsize=(3.1 * len(modes), 2.3 * len(levels)), constrained_layout=True)
    for i, level in enumerate(levels):
        for j, mode in enumerate(modes):
            ax = axes[i, j]
            mesh = meshes[(level.name, mode)]
            ax.set_aspect("equal")
            ax.axis("off")
            if i == 0:
                ax.set_title(mode.replace("_", "-"), fontsize=8)
            if j == 0:
                ax.text(-0.04, 0.5, f"{level.name}\nN={level.n}", transform=ax.transAxes, ha="right", va="center", fontsize=8)
            for element in mesh.elements:
                poly = polygon_func(mesh, element)
                face, edge = element_style(element.kind)
                ax.fill(poly[:, 0], poly[:, 1], facecolor=face, edgecolor=edge, linewidth=0.28)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_tool_corner_refinement_focus(
    meshes: dict[tuple[str, str], object],
    full_stem: Path,
    detail_stem: Path,
) -> None:
    full_cases = (
        ("Q4 swept, N=8", meshes[("fine", "all_q4")]),
        ("T4CNS, N=8", meshes[("fine", "t4cns")]),
        ("T6CNS, N=8", meshes[("fine", "t6cns")]),
    )
    fig, axes = plt.subplots(1, len(full_cases), figsize=(12.5, 3.0), constrained_layout=True)
    for ax, (title, mesh) in zip(axes, full_cases):
        draw_tool_mesh_panel(ax, mesh, title=title, xlim=(-0.3, 25.3), ylim=(-0.3, 9.3))
    fig.savefig(full_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(full_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    detail_cases = (
        ("T4CNS refined cap, N=8", meshes[("fine", "t4cns")]),
        ("T6CNS refined cap, N=8", meshes[("fine", "t6cns")]),
    )
    fig, axes = plt.subplots(1, len(detail_cases), figsize=(8.8, 4.2), constrained_layout=True)
    for ax, (title, mesh) in zip(axes, detail_cases):
        draw_tool_mesh_panel(ax, mesh, title=title, xlim=(2.55, 5.45), ylim=(2.15, 6.85))
    fig.savefig(detail_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(detail_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_tool_q4_size_tradeoff_focus(
    full_stem: Path,
    detail_stem: Path,
) -> None:
    full_cases = (
        ("Q4 swept", "all_q4"),
        ("T4CNS angle-capped", "t4cns"),
        ("T4CNS Q4-size driven", "t4cnsq"),
        ("T6CNS Q4-size driven", "t6cnsq"),
    )
    fig, axes = plt.subplots(1, len(full_cases), figsize=(15.0, 3.1), constrained_layout=True)
    for ax, (title, mode) in zip(axes, full_cases):
        mesh = build_tool_jig_mesh(mode=mode, n_layers=8, cap_subdivisions_per_side=4, x_divisions_multiplier=3)
        draw_tool_mesh_panel(ax, mesh, title=title, xlim=(-0.3, 25.3), ylim=(-0.3, 9.3))
    fig.savefig(full_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(full_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    detail_cases = (
        ("T4CNS angle-capped", "t4cns"),
        ("T4CNS Q4-size driven", "t4cnsq"),
        ("T6CNS Q4-size driven", "t6cnsq"),
    )
    fig, axes = plt.subplots(1, len(detail_cases), figsize=(11.2, 4.2), constrained_layout=True)
    for ax, (title, mode) in zip(axes, detail_cases):
        mesh = build_tool_jig_mesh(mode=mode, n_layers=8, cap_subdivisions_per_side=4, x_divisions_multiplier=3)
        draw_tool_mesh_panel(ax, mesh, title=title, xlim=(2.55, 5.45), ylim=(2.15, 6.85))
    fig.savefig(detail_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(detail_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_tool_uniform_cut_cell_focus(
    full_stem: Path,
    detail_stem: Path,
) -> None:
    levels = (2, 4, 8)
    fig, axes = plt.subplots(1, len(levels), figsize=(12.5, 3.1), constrained_layout=True)
    for ax, n_layers in zip(axes, levels):
        mesh = build_tool_jig_mesh(mode="cut_q4", n_layers=n_layers)
        draw_tool_mesh_panel(
            ax,
            mesh,
            title=f"Uniform Q4 + local cells, N={n_layers}",
            xlim=(-0.3, 25.3),
            ylim=(-0.3, 9.3),
        )
    fig.savefig(full_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(full_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(levels), figsize=(11.5, 4.2), constrained_layout=True)
    for ax, n_layers in zip(axes, levels):
        mesh = build_tool_jig_mesh(mode="cut_q4", n_layers=n_layers)
        draw_tool_mesh_panel(
            ax,
            mesh,
            title=f"cut cells, N={n_layers}",
            xlim=(2.55, 5.45),
            ylim=(2.15, 6.85),
        )
    fig.savefig(detail_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(detail_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_tool_mesh_panel(
    ax,
    mesh,
    *,
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    for element in mesh.elements:
        poly = tool_element_polygon(mesh, element)
        face, edge = element_style(element.kind)
        linewidth = 0.65 if element.kind != "Q4" else 0.32
        ax.add_patch(Polygon(poly, closed=True, facecolor=face, edgecolor=edge, linewidth=linewidth))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def write_tool_corner_audit(
    meshes: dict[tuple[str, str], object],
    rows: list[dict[str, float | int | str]],
    path: Path,
) -> None:
    audit_rows: list[dict[str, float | int | str]] = []
    for level in TOOL_LEVELS:
        for mode in ("all_q4", "t4cns", "t6cns"):
            mesh = meshes[(level.name, mode)]
            row = next(item for item in rows if item["level"] == level.name and item["mesh_mode"] == mode)
            over_connected, dangling, min_det = audit_tool_mesh_connectivity(mesh)
            audit_rows.append(
                {
                    "mode": mode,
                    "level": level.name,
                    "N": level.n,
                    "nodes": len(mesh.nodes),
                    "elements": len(mesh.elements),
                    "q4_elements": sum(1 for element in mesh.elements if element.kind == "Q4"),
                    "transition4c_elements": sum(1 for element in mesh.elements if element.kind == "T4C"),
                    "transition6c_elements": sum(1 for element in mesh.elements if element.kind == "T6C"),
                    "over_connected_edges": over_connected,
                    "dangling_transition_edges": dangling,
                    "min_transition_detJ": min_det,
                    "strain_energy": float(row["strain_energy"]),
                    "v_A": float(row["v_A"]),
                }
            )
    write_csv(audit_rows, path)


def audit_tool_mesh_connectivity(mesh) -> tuple[int, int, float]:
    edge_pairs = {
        "Q4": ((0, 1), (1, 2), (2, 3), (3, 0)),
        "T4": ((0, 1), (1, 3), (3, 2), (2, 0)),
        "T4C": ((0, 1), (1, 2), (2, 3), (3, 0)),
        "T5": ((0, 1), (1, 2), (2, 4), (4, 3), (3, 0)),
        "T6": ((0, 1), (1, 2), (2, 5), (5, 4), (4, 3), (3, 0)),
        "T6R": ((0, 1), (1, 2), (2, 5), (5, 4), (4, 3), (3, 0)),
        "T6C": ((0, 1), (1, 2), (2, 5), (5, 3), (3, 4), (4, 0)),
    }
    transition_edges = {
        "T4": ((1, 3), (3, 2), (2, 0)),
        "T4C": ((2, 3), (3, 0)),
        "T5": ((2, 4), (4, 3), (3, 0)),
        "T6": ((2, 5), (5, 4), (4, 3), (3, 0)),
        "T6R": ((2, 5), (5, 4), (4, 3), (3, 0)),
        "T6C": ((2, 5), (5, 3), (3, 4), (4, 0)),
    }
    edge_count: dict[tuple[int, int], int] = defaultdict(int)
    interface_keys: list[tuple[int, int]] = []
    for element in mesh.elements:
        for pair in edge_pairs[element.kind]:
            edge_count[edge_key(element.conn, pair)] += 1
        for pair in transition_edges.get(element.kind, ()):
            interface_keys.append(edge_key(element.conn, pair))

    over_connected = sum(1 for count in edge_count.values() if count > 2)
    dangling = sum(1 for key in interface_keys if edge_count[key] != 2)
    det_values = transition_det_values(mesh)
    min_det = float(np.min(det_values)) if det_values else float("nan")
    return over_connected, dangling, min_det


def edge_key(conn: tuple[int, ...], pair: tuple[int, int]) -> tuple[int, int]:
    a, b = conn[pair[0]], conn[pair[1]]
    return tuple(sorted((a, b)))


def transition_det_values(mesh) -> list[float]:
    values: list[float] = []
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        if element.kind == "T4C":
            assert element.angle is not None
            for xi in (0.2113248654, 0.5, 0.7886751346):
                for s in (0.2113248654, 0.5, 0.7886751346):
                    _, det = transition4c_B_matrix(coords, xi, s, element.angle)
                    values.append(float(det))
        elif element.kind == "T6C":
            assert element.angle is not None
            for xi in (0.1127016654, 0.25, 0.5, 0.75, 0.8872983346):
                for s in (0.1127016654, 0.5, 0.8872983346):
                    _, det = transition6c_B_matrix(coords, xi, s, element.angle)
                    values.append(float(det))
    return values


def element_style(kind: str) -> tuple[str, str]:
    if kind in {"C4"}:
        return "#fff7cc", "#b7791f"
    if kind in {"C5"}:
        return "#fde1ef", "#d53f8c"
    if kind in {"C6"}:
        return "#d9ecff", "#2b6cb0"
    if kind in {"T4"}:
        return "#fff0cf", "#b7791f"
    if kind in {"T4C"}:
        return "#fde1ef", "#b83280"
    if kind in {"T5", "AS4"}:
        return "#e3f2d9", "#2f7d32"
    if kind in {"T6", "T6C", "T6R", "AS6"}:
        return "#d9ecff", "#2b6cb0"
    return "#ffffff", "#555555"


def write_latex_summary(rows: list[dict[str, float | int | str]], path: Path) -> None:
    metric = "err_v_A_ref" if rows[0]["example"] == "tool_jig" else "err_point_p_von_mises_ref"
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\hline",
        r"Level & Mesh & $N$ & DOF & Energy & local metric & stable \\",
        r"\hline",
    ]
    for row in rows:
        mesh_name = str(row["mesh_mode"]).replace("_", r"\_")
        lines.append(
            f"{row['level']} & {mesh_name} & {int(row['N'])} & {int(row['dofs'])} & "
            f"{float(row['err_strain_energy_ref']):.3e} & {float(row[metric]):.3e} & {int(row['stable_solution'])} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
