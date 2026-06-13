from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorSolidGeometry,
    SolidMaterial,
    annular_sector_solid_mesh,
    annular_sector_solid_physical_coordinates,
    assemble_stiffness,
    element_results,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
    h20_shape_functions,
    inner_cylindrical_pressure_load,
    lame_plane_strain_stress,
    solve_dirichlet,
    von_mises_3d,
)


def main() -> None:
    params = dict(
        inner_radius=0.5,
        outer_radius=1.0,
        height=0.25,
        radial_divisions=12,
        angular_divisions=4,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    pressure = 5.0e6
    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    rows = []
    for element_name, factory in (
        ("curved_sector", annular_sector_solid_mesh),
        ("H8", h8_annular_sector_solid_mesh),
        ("H20", h20_annular_sector_solid_mesh),
    ):
        mesh = factory(**params)
        rows.extend(stress_profile_rows(mesh, material, pressure, params, element_name))

    write_csv(rows)
    save_plot(rows, params, pressure, material)
    summary = profile_summary(rows)
    write_summary_table(summary)
    print_profile_summary(summary)


def stress_profile_rows(
    mesh,
    material: SolidMaterial,
    pressure: float,
    params: dict,
    element_name: str,
) -> list[dict[str, float]]:
    K = assemble_stiffness(mesh, material.D)
    loads = inner_cylindrical_pressure_load(mesh, pressure)
    result = solve_dirichlet(K, loads, plane_strain_quarter_constraints(mesh))
    values = element_results(mesh, result.displacement, material.D)

    centers = element_center_coordinates(mesh)
    radii = np.linalg.norm(centers[:, :2], axis=1)
    theta = np.arctan2(centers[:, 1], centers[:, 0])
    cylindrical = cartesian_to_cylindrical_stress(values["stress"], theta)
    exact = lame_plane_strain_stress(
        radii,
        params["inner_radius"],
        params["outer_radius"],
        pressure,
        material.poisson_ratio,
    )
    exact_vm = von_mises_from_cylindrical(exact)

    rows = []
    for i in range(len(radii)):
        rows.append(
            {
                "element": element_name,
                "radius": float(radii[i]),
                "sigma_r": float(cylindrical[i, 0]),
                "sigma_theta": float(cylindrical[i, 1]),
                "sigma_z": float(cylindrical[i, 2]),
                "von_mises": float(values["von_mises"][i]),
                "exact_sigma_r": float(exact[i, 0]),
                "exact_sigma_theta": float(exact[i, 1]),
                "exact_sigma_z": float(exact[i, 2]),
                "exact_von_mises": float(exact_vm[i]),
            }
        )
    return average_by_radius(rows)


def element_center_coordinates(mesh) -> np.ndarray:
    element_type = mesh.element_type.upper()
    centers = []
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        if element_type == "ANNULAR_SECTOR_SOLID":
            geometry = AnnularSectorSolidGeometry.from_nodes(mesh.metadata["center"], coords)
            centers.append(
                annular_sector_solid_physical_coordinates(0.5, 0.5, 0.5, geometry)
            )
        elif element_type == "H8":
            centers.append(np.mean(coords, axis=0))
        elif element_type == "H20":
            centers.append(h20_shape_functions(0.0, 0.0, 0.0) @ coords)
        else:
            raise ValueError(f"Unsupported element type: {mesh.element_type}")
    return np.asarray(centers, dtype=float)


def plane_strain_quarter_constraints(mesh) -> dict[int, float]:
    prescribed: dict[int, float] = {}
    for node_id in range(len(mesh.nodes)):
        prescribed[3 * node_id + 2] = 0.0

    for node_id in mesh.node_sets["theta_start"]:
        prescribed[3 * int(node_id) + 1] = 0.0
    for node_id in mesh.node_sets["theta_end"]:
        prescribed[3 * int(node_id)] = 0.0
    return prescribed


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


def von_mises_from_cylindrical(cylindrical: np.ndarray) -> np.ndarray:
    sr = cylindrical[:, 0]
    st = cylindrical[:, 1]
    sz = cylindrical[:, 2]
    return np.sqrt(0.5 * ((sr - st) ** 2 + (st - sz) ** 2 + (sz - sr) ** 2))


def average_by_radius(rows: list[dict[str, float]]) -> list[dict[str, float]]:
    groups: dict[float, list[dict[str, float]]] = {}
    for row in rows:
        groups.setdefault(round(row["radius"], 10), []).append(row)

    averaged = []
    for _, group in sorted(groups.items()):
        item = {"element": group[0]["element"]}
        numeric_keys = [key for key in group[0] if key != "element"]
        for key in numeric_keys:
            item[key] = float(np.mean([row[key] for row in group]))
        averaged.append(item)
    return averaged


def write_csv(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "stress_distribution_profiles.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_summary_table(summary: list[dict]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "stress_distribution_profile_errors.tex"
    lines = [
        r"\begin{tabular}{lccc}",
        r"\hline",
        r"Element & $e_{\sigma_R}$ & $e_{\sigma_\theta}$ & $e_{\sigma_{vm}}$ \\",
        r"\hline",
    ]
    for item in summary:
        lines.append(
            f"{item['label']} & "
            f"{item['sigma_r']:.3e} & "
            f"{item['sigma_theta']:.3e} & "
            f"{item['von_mises']:.3e} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def save_plot(
    rows: list[dict[str, float]],
    params: dict,
    pressure: float,
    material: SolidMaterial,
) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "stress_distribution_profiles.png"

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    exact_r = np.linspace(params["inner_radius"], params["outer_radius"], 300)
    exact_stress = lame_plane_strain_stress(
        exact_r,
        params["inner_radius"],
        params["outer_radius"],
        pressure,
        material.poisson_ratio,
    )
    exact_vm = von_mises_from_cylindrical(exact_stress)

    plot_profile(
        axes[0],
        rows,
        exact_r,
        exact_stress[:, 0],
        "sigma_r",
        r"$\sigma_R$ [MPa]",
    )
    plot_profile(
        axes[1],
        rows,
        exact_r,
        exact_stress[:, 1],
        "sigma_theta",
        r"$\sigma_\theta$ [MPa]",
    )
    plot_profile(
        axes[2],
        rows,
        exact_r,
        exact_vm,
        "von_mises",
        r"$\sigma_{vm}$ [MPa]",
    )
    fig.suptitle("Stress distributions for the Lame benchmark")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"saved: {path}")


def plot_profile(
    ax,
    rows: list[dict[str, float]],
    exact_r: np.ndarray,
    exact_values: np.ndarray,
    key: str,
    ylabel: str,
) -> None:
    styles = {
        "curved_sector": {"marker": "o", "label": "proposed"},
        "H8": {"marker": "s", "label": "H8"},
        "H20": {"marker": "^", "label": "H20"},
    }
    ax.plot(exact_r, exact_values / 1.0e6, color="black", linewidth=2.4, label="Lame solution")
    for element, style in styles.items():
        data = [row for row in rows if row["element"] == element]
        data.sort(key=lambda row: row["radius"])
        ax.plot(
            [row["radius"] for row in data],
            [row[key] / 1.0e6 for row in data],
            linestyle="none",
            markersize=4.8,
            markeredgewidth=0.8,
            markerfacecolor="none" if element == "H20" else None,
            **style,
        )
    ax.set_xlabel("radius [m]")
    ax.set_ylabel(ylabel)
    ax.grid(True, linewidth=0.4, alpha=0.35)
    ax.legend(fontsize=8)


def profile_summary(rows: list[dict[str, float]]) -> list[dict]:
    labels = {
        "curved_sector": "proposed",
        "H8": "H8",
        "H20": "H20",
    }
    summary = []
    for element in ("curved_sector", "H8", "H20"):
        data = [row for row in rows if row["element"] == element]
        summary.append(
            {
                "element": element,
                "label": labels[element],
                "sigma_r": relative_rms(data, "sigma_r", "exact_sigma_r"),
                "sigma_theta": relative_rms(data, "sigma_theta", "exact_sigma_theta"),
                "von_mises": relative_rms(data, "von_mises", "exact_von_mises"),
            }
        )
    return summary


def print_profile_summary(summary: list[dict]) -> None:
    print("Stress profile relative RMS errors")
    print("element        sigma_r     sigma_theta   von_mises")
    for item in summary:
        print(
            f"{item['element']:<14}"
            f"{item['sigma_r']:>10.3e}"
            f"{item['sigma_theta']:>14.3e}"
            f"{item['von_mises']:>12.3e}"
        )


def relative_rms(rows: list[dict[str, float]], key: str, exact_key: str) -> float:
    values = np.array([row[key] for row in rows], dtype=float)
    exact = np.array([row[exact_key] for row in rows], dtype=float)
    return float(np.sqrt(np.mean((values - exact) ** 2)) / np.max(np.abs(exact)))


if __name__ == "__main__":
    main()
