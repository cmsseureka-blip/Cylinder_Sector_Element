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
    annular_sector_solid_mesh,
    annular_sector_solid_volume,
    h8_annular_sector_solid_mesh,
    h8_volume,
    h20_annular_sector_solid_mesh,
    h20_volume,
)
from plate_element.hexahedron import h20_shape_derivatives  # noqa: E402


def main() -> None:
    params = dict(
        inner_radius=0.5,
        outer_radius=1.0,
        height=0.25,
        radial_divisions=1,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    angular_cases = [1, 2, 4, 8, 16]

    rows = []
    for angular_divisions in angular_cases:
        for element_name, factory in (
            ("curved_sector", annular_sector_solid_mesh),
            ("H8", h8_annular_sector_solid_mesh),
            ("H20", h20_annular_sector_solid_mesh),
        ):
            mesh = factory(**params, angular_divisions=angular_divisions)
            exact_volume = sector_volume(**params)
            numerical_volume = mesh_volume(mesh)
            exact_area = inner_surface_area(**params)
            numerical_area = mesh_inner_surface_area(mesh)
            rows.append(
                {
                    "element": element_name,
                    "angular_divisions": angular_divisions,
                    "nodes": len(mesh.nodes),
                    "elements": len(mesh.elements),
                    "dof": mesh.dofs_per_node * len(mesh.nodes),
                    "relative_volume_error": relative_error(
                        numerical_volume, exact_volume
                    ),
                    "relative_inner_area_error": relative_error(numerical_area, exact_area),
                }
            )

    write_csv(rows)
    write_latex(rows)
    print_table(rows)
    save_plot(rows)


def sector_volume(
    inner_radius: float,
    outer_radius: float,
    height: float,
    theta_start: float,
    theta_end: float,
    **_: object,
) -> float:
    return float(
        0.5
        * (outer_radius * outer_radius - inner_radius * inner_radius)
        * (theta_end - theta_start)
        * height
    )


def inner_surface_area(
    inner_radius: float,
    height: float,
    theta_start: float,
    theta_end: float,
    **_: object,
) -> float:
    return float(inner_radius * (theta_end - theta_start) * height)


def mesh_volume(mesh) -> float:
    element_type = mesh.element_type.upper()
    if element_type == "ANNULAR_SECTOR_SOLID":
        center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
        return float(
            sum(
                annular_sector_solid_volume(
                    AnnularSectorSolidGeometry.from_nodes(center, mesh.nodes[conn])
                )
                for conn in mesh.elements
            )
        )
    if element_type == "H8":
        return float(sum(h8_volume(mesh.nodes[conn]) for conn in mesh.elements))
    if element_type == "H20":
        return float(sum(h20_volume(mesh.nodes[conn]) for conn in mesh.elements))
    raise ValueError(f"Unsupported element type: {mesh.element_type}")


def mesh_inner_surface_area(mesh) -> float:
    element_type = mesh.element_type.upper()
    center = np.asarray(mesh.metadata["center"], dtype=float).reshape(2)
    inner_radius = float(mesh.metadata["inner_radius"])
    total = 0.0
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        if element_type == "ANNULAR_SECTOR_SOLID":
            geometry = AnnularSectorSolidGeometry.from_nodes(center, coords)
            if np.isclose(geometry.inner_radius, inner_radius):
                total += geometry.inner_radius * geometry.angle * geometry.height
        elif element_type == "H8":
            total += h8_inner_face_area(coords, center, inner_radius)
        elif element_type == "H20":
            total += h20_inner_face_area(coords, center, inner_radius)
        else:
            raise ValueError(f"Unsupported element type: {mesh.element_type}")
    return float(total)


def h8_inner_face_area(coords: np.ndarray, center: np.ndarray, inner_radius: float) -> float:
    face_ids = np.array([0, 3, 7, 4], dtype=int)
    face_coords = coords[face_ids]
    radii = np.linalg.norm(face_coords[:, :2] - center, axis=1)
    if not np.allclose(radii, inner_radius):
        return 0.0

    points, weights = np.polynomial.legendre.leggauss(4)
    area = 0.0
    for s, ws in zip(points, weights):
        for t, wt in zip(points, weights):
            _, dN_ds, dN_dt = q4_face_shape(float(s), float(t))
            tangent_s = dN_ds @ face_coords
            tangent_t = dN_dt @ face_coords
            area += ws * wt * np.linalg.norm(np.cross(tangent_s, tangent_t))
    return float(area)


def h20_inner_face_area(coords: np.ndarray, center: np.ndarray, inner_radius: float) -> float:
    face_ids = np.array([0, 3, 7, 4, 11, 15, 19, 16], dtype=int)
    radii = np.linalg.norm(coords[face_ids, :2] - center, axis=1)
    if not np.allclose(radii, inner_radius):
        return 0.0

    points, weights = np.polynomial.legendre.leggauss(6)
    area = 0.0
    for eta, we in zip(points, weights):
        for zeta, wz in zip(points, weights):
            dN = h20_shape_derivatives(-1.0, float(eta), float(zeta))
            tangent_eta = dN[1] @ coords
            tangent_zeta = dN[2] @ coords
            area += we * wz * np.linalg.norm(np.cross(tangent_eta, tangent_zeta))
    return float(area)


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
    dN_ds = 0.25 * np.array(
        [
            -(1.0 - t),
            1.0 - t,
            1.0 + t,
            -(1.0 + t),
        ],
        dtype=float,
    )
    dN_dt = 0.25 * np.array(
        [
            -(1.0 - s),
            -(1.0 + s),
            1.0 + s,
            1.0 - s,
        ],
        dtype=float,
    )
    return N, dN_ds, dN_dt


def relative_error(value: float, exact: float) -> float:
    return float(abs(value - exact) / abs(exact))


def write_csv(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "geometry_exactness_study.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_latex(rows: list[dict[str, float]]) -> None:
    by_case = index_by_case(rows)
    lines = [
        r"\begin{tabular}{rlll}",
        r"\hline",
        r"Ang. div. & DOF (c/H8/H20) & Volume err. (c/H8/H20) & Inner area err. (c/H8/H20) \\",
        r"\hline",
    ]
    for angular_divisions in sorted(by_case):
        curved = by_case[angular_divisions]["curved_sector"]
        h8 = by_case[angular_divisions]["H8"]
        h20 = by_case[angular_divisions]["H20"]
        lines.append(
            " & ".join(
                [
                    str(angular_divisions),
                    triple(curved, h8, h20, "dof", integer=True),
                    triple(curved, h8, h20, "relative_volume_error"),
                    triple(curved, h8, h20, "relative_inner_area_error"),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path = ROOT / "output" / "geometry_exactness_table.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def index_by_case(rows: list[dict[str, float]]) -> dict[int, dict[str, dict[str, float]]]:
    by_case = {}
    for row in rows:
        by_case.setdefault(int(row["angular_divisions"]), {})[row["element"]] = row
    return by_case


def print_table(rows: list[dict[str, float]]) -> None:
    by_case = index_by_case(rows)
    print("Geometry exactness, quarter cylinder")
    print("ang div  volume err curved/H8/H20   inner area err curved/H8/H20")
    for angular_divisions in sorted(by_case):
        curved = by_case[angular_divisions]["curved_sector"]
        h8 = by_case[angular_divisions]["H8"]
        h20 = by_case[angular_divisions]["H20"]
        print(
            f"{angular_divisions:>7d}  "
            f"{triple(curved, h8, h20, 'relative_volume_error'):>33}   "
            f"{triple(curved, h8, h20, 'relative_inner_area_error')}"
        )


def save_plot(rows: list[dict[str, float]]) -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "geometry_exactness_study.png"

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), constrained_layout=True)
    plot_metric(axes[0], rows, "relative_volume_error", "volume error")
    plot_metric(
        axes[1],
        rows,
        "relative_inner_area_error",
        "inner surface area error",
    )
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
        data.sort(key=lambda row: row["angular_divisions"])
        ax.plot(
            [row["angular_divisions"] for row in data],
            [max(float(row[key]), 1.0e-16) for row in data],
            linewidth=2.0,
            **style,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("angular divisions over 90 deg")
    ax.set_ylabel("relative error")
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
