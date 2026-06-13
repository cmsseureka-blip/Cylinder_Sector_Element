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
from convergence_lame_stress import solve_stress_case  # noqa: E402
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
        angular_divisions=8,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    radial_cases = [2, 4, 8, 12, 16, 24]
    pressure = 5.0e6
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    rows = []
    for radial_divisions in radial_cases:
        case_params = {**params, "radial_divisions": radial_divisions}
        for element_name, factory in (
            ("curved_sector", annular_sector_solid_mesh),
            ("H8", h8_annular_sector_solid_mesh),
            ("H20", h20_annular_sector_solid_mesh),
        ):
            mesh = factory(**case_params)
            disp = solve_lame_case(mesh, material, pressure, case_params)
            stress = solve_stress_case(mesh, material, pressure, case_params)
            rows.append(
                {
                    "element": element_name,
                    "radial_divisions": radial_divisions,
                    "angular_divisions": params["angular_divisions"],
                    "axial_divisions": params["axial_divisions"],
                    "nodes": len(mesh.nodes),
                    "elements": len(mesh.elements),
                    "dof": mesh.dofs_per_node * len(mesh.nodes),
                    "relative_rms_error": disp["relative_rms_error"],
                    "sigma_theta_error": stress["sigma_theta_error"],
                    "von_mises_error": stress["von_mises_error"],
                }
            )

    write_csv(rows)
    write_latex(rows)
    print_table(rows)
    save_plot(rows)


def write_csv(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "lame_radial_convergence.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_latex(rows: list[dict[str, float]]) -> None:
    by_case = index_by_case(rows)
    lines = [
        r"\begin{tabular}{rllll}",
        r"\hline",
        (
            r"Rad. div. & DOF (c/H8/H20) & $e_u$ (c/H8/H20) & "
            r"$e_{\theta}$ (c/H8/H20) & $e_{vm}$ (c/H8/H20) \\"
        ),
        r"\hline",
    ]
    for radial_divisions in sorted(by_case):
        curved = by_case[radial_divisions]["curved_sector"]
        h8 = by_case[radial_divisions]["H8"]
        h20 = by_case[radial_divisions]["H20"]
        lines.append(
            " & ".join(
                [
                    str(radial_divisions),
                    triple(curved, h8, h20, "dof", integer=True),
                    triple(curved, h8, h20, "relative_rms_error"),
                    triple(curved, h8, h20, "sigma_theta_error"),
                    triple(curved, h8, h20, "von_mises_error"),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path = ROOT / "output" / "lame_radial_convergence_table.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def index_by_case(rows: list[dict[str, float]]) -> dict[int, dict[str, dict[str, float]]]:
    by_case = {}
    for row in rows:
        by_case.setdefault(int(row["radial_divisions"]), {})[row["element"]] = row
    return by_case


def print_table(rows: list[dict[str, float]]) -> None:
    by_case = index_by_case(rows)
    print("Lame radial convergence, quarter thick cylinder, plane strain")
    print("rad div  DOF curved/H8/H20   disp err curved/H8/H20   hoop err curved/H8/H20")
    for radial_divisions in sorted(by_case):
        curved = by_case[radial_divisions]["curved_sector"]
        h8 = by_case[radial_divisions]["H8"]
        h20 = by_case[radial_divisions]["H20"]
        print(
            f"{radial_divisions:>7d}  "
            f"{triple(curved, h8, h20, 'dof', integer=True):>17}   "
            f"{triple(curved, h8, h20, 'relative_rms_error'):>33}   "
            f"{triple(curved, h8, h20, 'sigma_theta_error')}"
        )


def save_plot(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "lame_radial_convergence.png"

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    plot_metric(axes[0], rows, "relative_rms_error", "radial displacement")
    plot_metric(axes[1], rows, "sigma_theta_error", "hoop stress")
    plot_metric(axes[2], rows, "von_mises_error", "von Mises stress")
    fig.savefig(path, dpi=180)
    print(f"saved: {path}")


def plot_metric(ax, rows: list[dict[str, float]], key: str, title: str) -> None:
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
            [row[key] for row in data],
            linewidth=2.0,
            **style,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total displacement DOF")
    ax.set_ylabel("relative RMS error")
    ax.set_title(title)
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax.legend()


def triple(
    curved: dict[str, float],
    h8: dict[str, float],
    h20: dict[str, float],
    key: str,
    integer: bool = False,
) -> str:
    if integer:
        return f"{int(curved[key])}/{int(h8[key])}/{int(h20[key])}"
    return f"{curved[key]:.3e}/{h8[key]:.3e}/{h20[key]:.3e}"


if __name__ == "__main__":
    main()
