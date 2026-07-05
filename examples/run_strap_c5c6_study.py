from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from plate_element.material import PlaneStressMaterial  # noqa: E402
from run_reference_strap_plate_comparison import (  # noqa: E402
    Element,
    Mesh,
    build_strap_mesh,
    element_polygon,
    element_value,
    solve_strap_case,
)

OUT = ROOT / "output" / "strap_c5c6_study"


@dataclass(frozen=True)
class Level:
    name: str
    n: int


@dataclass(frozen=True)
class Mode:
    key: str
    builder_mode: str
    label: str


LEVELS = (
    Level("coarse", 4),
    Level("medium", 6),
    Level("fine", 9),
    Level("very_fine", 23),
    Level("reference", 50),
)

MODES = (
    Mode("all_q4", "all_q4", "all-Q4 chordal"),
    Mode("q4_c6", "as6_t6", "Q4 + C6 local cells"),
    Mode("q4_c5c6_split", "as6_c5_split", "Q4 + split C5/C6 local cells"),
    Mode("q4_c5c6_refined", "as6_c5_refined", "Q4 + refined split C5/C6 cells"),
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.30)

    rows: list[dict[str, float | int | str]] = []
    stored: dict[tuple[str, str], tuple[Mesh, np.ndarray]] = {}
    for level in LEVELS:
        for mode in MODES:
            mesh = build_strap_mesh(mode.builder_mode, strip_divisions=level.n)
            result = solve_strap_case(mesh, material)
            stored[(mode.key, level.name)] = (mesh, np.asarray(result["displacement"], dtype=float))
            row = make_row(mode, level, mesh, result)
            rows.append(row)
            print(format_console_row(row))

    add_reference_errors(rows, reference_mode="q4_c6", reference_level="reference")
    write_csv(rows, OUT / "strap_c5c6_results.csv")
    write_latex_table(rows, OUT / "strap_c5c6_results_table.tex")
    write_connectivity_audit(stored, OUT / "strap_c5c6_connectivity_audit.csv")
    draw_mesh_panels(stored, OUT / "strap_c5c6_mesh_levels")
    draw_stress_comparison(stored, material, level_name="fine", stem=OUT / "strap_c5c6_stress_comparison_fine")
    draw_convergence(rows, OUT / "strap_c5c6_convergence")


def make_row(
    mode: Mode,
    level: Level,
    mesh: Mesh,
    result: dict[str, float | str | np.ndarray],
) -> dict[str, float | int | str]:
    c5_count = sum(1 for element in mesh.elements if element.kind in {"T5", "C5"})
    c6_count = sum(1 for element in mesh.elements if element.kind in {"T6", "AS6"})
    auxiliary_4_count = sum(1 for element in mesh.elements if element.kind in {"T4", "AS4"})
    local_count = c5_count + c6_count + auxiliary_4_count
    return {
        "example": "strap_plate",
        "level": level.name,
        "N": level.n,
        "mesh_mode": mode.key,
        "mesh_label": mode.label,
        "nodes": int(result["nodes"]),
        "dofs": int(result["dofs"]),
        "q4_elements": int(result["q4_elements"]),
        "c5_elements": c5_count,
        "c6_elements": c6_count,
        "auxiliary_4node_local_elements": auxiliary_4_count,
        "local_cell_elements": local_count,
        "q4_max_aspect": float(result["q4_max_aspect"]),
        "strain_energy": float(result["strain_energy"]),
        "point_p_von_mises": float(result["point_p_von_mises"]),
        "max_von_mises": float(result["max_von_mises"]),
        "total_vertical_reaction": float(result["total_vertical_reaction"]),
        "total_reference_load": float(result["total_reference_load"]),
        "hole_boundary_error": float(result["hole_boundary_error"]),
        "hole_area_error": float(result["hole_area_error"]),
    }


def add_reference_errors(rows: list[dict[str, float | int | str]], *, reference_mode: str, reference_level: str) -> None:
    reference = next(row for row in rows if row["mesh_mode"] == reference_mode and row["level"] == reference_level)
    for metric in ("strain_energy", "point_p_von_mises", "max_von_mises"):
        ref_value = float(reference[metric])
        for row in rows:
            row[f"err_{metric}_ref"] = abs(float(row[metric]) - ref_value) / abs(ref_value)


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_connectivity_audit(stored: dict[tuple[str, str], tuple[Mesh, np.ndarray]], path: Path) -> None:
    rows = []
    for mode in MODES:
        for level in LEVELS:
            mesh, _ = stored[(mode.key, level.name)]
            audit = audit_mesh_connectivity(mesh)
            rows.append(
                {
                    "mesh_mode": mode.key,
                    "level": level.name,
                    "N": level.n,
                    **audit,
                }
            )
    write_csv(rows, path)


def audit_mesh_connectivity(mesh: Mesh) -> dict[str, int]:
    edge_pairs = {
        "Q4": ((0, 1), (1, 2), (2, 3), (3, 0)),
        "T4": ((0, 1), (1, 3), (3, 2), (2, 0)),
        "T5": ((0, 1), (1, 2), (2, 4), (4, 3), (3, 0)),
        "T6": ((0, 1), (1, 2), (2, 5), (5, 4), (4, 3), (3, 0)),
        "AS4": ((0, 1), (1, 2), (2, 3), (3, 0)),
        "AS6": ((0, 1), (1, 3), (3, 5), (5, 4), (4, 2), (2, 0)),
    }
    local_interface_pairs = {
        "T4": ((1, 3), (3, 2), (2, 0)),
        "T5": ((2, 4), (4, 3), (3, 0)),
        "T6": ((2, 5), (5, 4), (4, 3), (3, 0)),
        "AS4": ((1, 2),),
        "AS6": ((1, 3), (3, 5)),
    }
    edge_count: dict[tuple[int, int], int] = {}
    expected_interface_edges: list[tuple[int, int]] = []
    for element in mesh.elements:
        for pair in edge_pairs.get(element.kind, ()):
            key = edge_key(element.conn, pair)
            edge_count[key] = edge_count.get(key, 0) + 1
        for pair in local_interface_pairs.get(element.kind, ()):
            key = edge_key(element.conn, pair)
            if is_rectangular_arm_attachment(mesh.nodes[list(key)]):
                expected_interface_edges.append(key)
    return {
        "over_connected_edges": sum(1 for count in edge_count.values() if count > 2),
        "checked_interface_edges": len(expected_interface_edges),
        "bad_interface_edges": sum(1 for key in expected_interface_edges if edge_count.get(key, 0) != 2),
    }


def edge_key(conn: tuple[int, ...], pair: tuple[int, int]) -> tuple[int, int]:
    return tuple(sorted((int(conn[pair[0]]), int(conn[pair[1]]))))


def is_rectangular_arm_attachment(points: np.ndarray) -> bool:
    pts = np.asarray(points, dtype=float)
    (x0, y0), (x1, y1) = pts
    xmin, xmax = sorted((x0, x1))
    ymin, ymax = sorted((y0, y1))
    tol = 1.0e-9
    if abs(y0 - 0.06) < tol and abs(y1 - 0.06) < tol and xmin >= -tol and xmax <= 0.06 + tol:
        return True
    if abs(x0 - 0.06) < tol and abs(x1 - 0.06) < tol and ymin >= -tol and ymax <= 0.06 + tol:
        return True
    if abs(y0 - 0.17) < tol and abs(y1 - 0.17) < tol and xmin >= -tol and xmax <= 0.06 + tol:
        return True
    if abs(x0 - 0.17) < tol and abs(x1 - 0.17) < tol and ymin >= -tol and ymax <= 0.06 + tol:
        return True
    return False


def write_latex_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{llrrrrrrrrrr}",
        r"\hline",
        r"Mesh & Level & $N$ & DOF & Q4 & C5 & C6 & Aux. & $U$ & $e_U$ & $\sigma_\mathrm{vm}(P)$ & $e_P$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} & {} & {:.4e} & {:.3e} & {:.3e} & {:.3e} \\\\".format(
                str(row["mesh_label"]),
                str(row["level"]),
                int(row["N"]),
                int(row["dofs"]),
                int(row["q4_elements"]),
                int(row["c5_elements"]),
                int(row["c6_elements"]),
                int(row["auxiliary_4node_local_elements"]),
                float(row["strain_energy"]),
                float(row["err_strain_energy_ref"]),
                float(row["point_p_von_mises"]),
                float(row["err_point_p_von_mises_ref"]),
            )
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def draw_mesh_panels(stored: dict[tuple[str, str], tuple[Mesh, np.ndarray]], stem: Path) -> None:
    levels = ("coarse", "fine", "very_fine")
    fig, axes = plt.subplots(len(levels), len(MODES), figsize=(16.2, 11.0), constrained_layout=True)
    for iy, level in enumerate(levels):
        for ix, mode in enumerate(MODES):
            ax = axes[iy, ix]
            mesh, _ = stored[(mode.key, level)]
            draw_mesh(ax, mesh)
            ax.set_title(f"{mode.label}, {level}", fontsize=9)
            ax.set_xlim(-0.012, 0.245)
            ax.set_ylim(-0.012, 0.245)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_mesh(ax, mesh: Mesh) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    for element in mesh.elements:
        poly = element_polygon(mesh, element)
        face, edge, lw = style_for_element(element)
        ax.add_patch(Polygon(poly, closed=True, facecolor=face, edgecolor=edge, linewidth=lw))
    ax.scatter(mesh.nodes[:, 0], mesh.nodes[:, 1], s=2.0, color="#545454", zorder=4)


def style_for_element(element: Element) -> tuple[str, str, float]:
    if element.kind == "Q4":
        return "#ffffff", "#6f6f6f", 0.28
    if element.kind in {"T6", "AS6"}:
        return "#d9ecff", "#2b6cb0", 0.48
    if element.kind in {"T5", "C5"}:
        return "#e5f4dd", "#2f7d32", 0.48
    return "#eef4ff", "#6b7aa6", 0.38


def draw_stress_comparison(
    stored: dict[tuple[str, str], tuple[Mesh, np.ndarray]],
    material: PlaneStressMaterial,
    *,
    level_name: str,
    stem: Path,
) -> None:
    pairs = [(mode, *stored[(mode.key, level_name)]) for mode in MODES]
    values = [
        element_value(mesh, element, displacement, material)
        for _, mesh, displacement in pairs
        for element in mesh.elements
    ]
    vmin = float(min(values))
    vmax = float(np.percentile(values, 96.0))
    fig, axes = plt.subplots(1, len(pairs), figsize=(8.6, 4.4), constrained_layout=True)
    collection = None
    for ax, (mode, mesh, displacement) in zip(axes, pairs):
        patches = [Polygon(element_polygon(mesh, element), closed=True) for element in mesh.elements]
        colors = [element_value(mesh, element, displacement, material) for element in mesh.elements]
        collection = PatchCollection(patches, cmap="viridis", edgecolor="#444444", linewidth=0.18)
        collection.set_array(np.asarray(colors, dtype=float))
        collection.set_clim(vmin, vmax)
        ax.add_collection(collection)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-0.012, 0.245)
        ax.set_ylim(-0.012, 0.245)
        ax.set_title(mode.label, fontsize=9)
    assert collection is not None
    cbar = fig.colorbar(collection, ax=axes, shrink=0.82)
    cbar.set_label(r"$\sigma_\mathrm{vm}$")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_convergence(rows: list[dict[str, float | int | str]], stem: Path) -> None:
    metrics = (
        ("err_strain_energy_ref", r"$e_U$"),
        ("err_point_p_von_mises_ref", r"$e_{\sigma_\mathrm{vm}(P)}$"),
    )
    fig, axes = plt.subplots(1, len(metrics), figsize=(8.4, 3.6), constrained_layout=True)
    markers = {"all_q4": "o", "q4_c6": "s", "q4_c5c6_split": "^", "q4_c5c6_refined": "D"}
    colors = {"all_q4": "#4b5563", "q4_c6": "#2563eb", "q4_c5c6_split": "#2f7d32", "q4_c5c6_refined": "#c2410c"}
    for ax, (metric, ylabel) in zip(axes, metrics):
        for mode in MODES:
            mode_rows = [row for row in rows if row["mesh_mode"] == mode.key and float(row[metric]) > 0.0]
            x = np.asarray([float(row["dofs"]) for row in mode_rows])
            y = np.asarray([float(row[metric]) for row in mode_rows])
            ax.loglog(x, y, marker=markers[mode.key], color=colors[mode.key], label=mode.label)
        ax.set_xlabel("DOF")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", color="#d7d7d7", linewidth=0.45)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def format_console_row(row: dict[str, float | int | str]) -> dict[str, float | int | str]:
    return {
        "mesh": row["mesh_mode"],
        "level": row["level"],
        "dofs": row["dofs"],
        "q4": row["q4_elements"],
        "c6": row["c6_elements"],
        "aux4": row["auxiliary_4node_local_elements"],
        "energy": row["strain_energy"],
        "sigmaP": row["point_p_von_mises"],
    }


if __name__ == "__main__":
    main()
