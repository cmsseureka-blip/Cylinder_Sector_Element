from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from compare_lame_pressure_solid import solve_lame_case  # noqa: E402
from plate_element import (  # noqa: E402
    SolidMaterial,
    annular_sector_solid_mesh,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
)


def main() -> None:
    params = dict(
        inner_radius=0.5,
        outer_radius=1.0,
        height=0.25,
        radial_divisions=12,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    angular_cases = [1, 2, 4, 8, 16]
    pressure = 5.0e6
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    rows = []
    for angular_divisions in angular_cases:
        for element_name, factory in (
            ("curved_sector", annular_sector_solid_mesh),
            ("H8", h8_annular_sector_solid_mesh),
            ("H20", h20_annular_sector_solid_mesh),
        ):
            mesh = factory(**params, angular_divisions=angular_divisions)
            metrics = solve_lame_case(mesh, material, pressure, params)
            rows.append(
                {
                    "element": element_name,
                    "radial_divisions": params["radial_divisions"],
                    "angular_divisions": angular_divisions,
                    "axial_divisions": params["axial_divisions"],
                    "nodes": len(mesh.nodes),
                    "elements": len(mesh.elements),
                    "dof": mesh.dofs_per_node * len(mesh.nodes),
                    "relative_rms_error": metrics["relative_rms_error"],
                    "outer_mean_error": metrics["outer_mean_error"],
                    "max_radial_displacement": metrics["max_radial_displacement"],
                }
            )

    write_csv(rows)
    print_table(rows)
    save_plot(rows)


def write_csv(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "lame_dof_convergence.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {out_path}")


def print_table(rows: list[dict[str, float]]) -> None:
    by_case = {}
    for row in rows:
        by_case.setdefault(row["angular_divisions"], {})[row["element"]] = row

    print("Lame DOF convergence, quarter thick cylinder, plane strain")
    print("ang div  DOF curved/H8/H20   RMS err curved/H8/H20")
    for angular_divisions in sorted(by_case):
        curved = by_case[angular_divisions]["curved_sector"]
        h8 = by_case[angular_divisions]["H8"]
        h20 = by_case[angular_divisions]["H20"]
        print(
            f"{angular_divisions:>7d}  "
            f"{curved['dof']:>4d}/{h8['dof']:>4d}/{h20['dof']:>4d}   "
            f"{curved['relative_rms_error']:>10.3e} / "
            f"{h8['relative_rms_error']:>10.3e} / "
            f"{h20['relative_rms_error']:>10.3e}"
        )


def save_plot(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "lame_dof_convergence.png"

    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    styles = {
        "curved_sector": {"marker": "o", "label": "curved sector"},
        "H8": {"marker": "s", "label": "H8"},
        "H20": {"marker": "^", "label": "H20"},
    }
    for element, style in styles.items():
        data = [row for row in rows if row["element"] == element]
        data.sort(key=lambda row: row["dof"])
        ax.plot(
            [row["dof"] for row in data],
            [row["relative_rms_error"] for row in data],
            linewidth=2.0,
            **style,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total displacement DOF")
    ax.set_ylabel("relative RMS radial displacement error")
    ax.set_title("Lame benchmark: error vs DOF")
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax.legend()
    fig.savefig(out_path, dpi=180)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
