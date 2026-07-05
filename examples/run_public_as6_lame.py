from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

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
    element_results,
    inner_circular_pressure_load_2d,
    lame_plane_stress_displacement,
    q4_annular_sector_mesh,
    solve_dirichlet,
    von_mises_plane_stress,
)
from plate_element.elements import q4_B_matrix  # noqa: E402
from plate_element.solver import element_dofs, node_dofs  # noqa: E402


def main() -> None:
    args = parse_args()
    cfg = read_key_value_input(args.input)
    output_dir = resolve_output_dir(cfg.get("output_dir", "output/public_as6_lame"))
    output_dir.mkdir(parents=True, exist_ok=True)

    mesh = build_mesh(cfg)
    material = PlaneStressMaterial(
        young_modulus=as_float(cfg, "young_modulus"),
        poisson_ratio=as_float(cfg, "poisson_ratio"),
    )
    thickness = as_float(cfg, "thickness")
    pressure = as_float(cfg, "inner_pressure")

    # Paper Eq. (eq:trig_plate_stiffness): assemble K_e into the global K.
    K = assemble_stiffness(mesh, material.D, thickness=thickness)

    # Lame benchmark loading: exact circular integration for AS6/curved4,
    # chordal integration for Q4, as described in Section sec:lame_2d_cylinder_benchmark.
    loads = inner_circular_pressure_load_2d(mesh, pressure, thickness)

    prescribed = symmetry_boundary_conditions(mesh)
    result = solve_dirichlet(K, loads, prescribed)

    summary = summarize_solution(cfg, mesh, material, result.displacement, K.nnz)
    stresses = element_results(mesh, result.displacement, material.D)

    stem = str(cfg.get("name", "public_as6_lame"))
    write_summary(output_dir / f"{stem}_summary.txt", cfg, summary)
    write_nodal_csv(output_dir / f"{stem}_nodes.csv", mesh, result.displacement, result.reactions)
    write_element_csv(output_dir / f"{stem}_elements.csv", mesh, stresses)
    draw_mesh(mesh, output_dir / f"{stem}_mesh.png")
    draw_deformed_mesh(mesh, result.displacement, output_dir / f"{stem}_deformed.png")
    field_paths = draw_field_plots(mesh, result.displacement, material.D, output_dir, stem)

    print(f"saved: {output_dir / f'{stem}_summary.txt'}")
    print(f"saved: {output_dir / f'{stem}_nodes.csv'}")
    print(f"saved: {output_dir / f'{stem}_elements.csv'}")
    print(f"saved: {output_dir / f'{stem}_mesh.png'}")
    print(f"saved: {output_dir / f'{stem}_deformed.png'}")
    for path in field_paths:
        print(f"saved: {path}")
    print()
    print(format_summary(summary))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a public AS6/curved4/Q4 Lame annulus example from a text input file."
    )
    parser.add_argument(
        "--input",
        default=str(ROOT / "inputs" / "public_as6_lame_quarter_annulus.txt"),
        help="Path to key=value input file.",
    )
    return parser.parse_args()


def read_key_value_input(path_like: str | Path) -> dict[str, str]:
    path = Path(path_like)
    if not path.is_absolute():
        path = ROOT / path
    cfg: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"expected key = value line, got: {raw!r}")
        key, value = line.split("=", 1)
        cfg[key.strip().lower()] = value.strip()
    return cfg


def resolve_output_dir(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def build_mesh(cfg: dict[str, str]):
    element = cfg.get("element", "AS6").strip().lower()
    params = {
        "inner_radius": as_float(cfg, "inner_radius"),
        "outer_radius": as_float(cfg, "outer_radius"),
        "theta_start": math.radians(as_float(cfg, "theta_start_deg")),
        "theta_end": math.radians(as_float(cfg, "theta_end_deg")),
        "radial_divisions": as_int(cfg, "radial_divisions"),
        "angular_divisions": as_int(cfg, "angular_divisions"),
    }
    if element == "as6":
        # Paper Eq. (eq:six_node_2d_ordering): six-node trigonometric annular sector.
        return annular_sector_trig_mesh(**params)
    if element == "curved4":
        # Four-node exact circular mapping with ordinary bilinear nodal interpolation.
        return annular_sector_mesh(**params)
    if element == "q4":
        # Straight-sided chordal Q4 comparison mesh.
        return q4_annular_sector_mesh(**params)
    raise ValueError("element must be AS6, curved4, or Q4")


def symmetry_boundary_conditions(mesh) -> dict[int, float]:
    prescribed: dict[int, float] = {}
    tol = 1.0e-10
    for node_id, (x, y) in enumerate(mesh.nodes):
        ux, uy = node_dofs(node_id)
        if abs(x) <= tol:
            prescribed[ux] = 0.0
        if abs(y) <= tol:
            prescribed[uy] = 0.0
    return prescribed


def summarize_solution(
    cfg: dict[str, str],
    mesh,
    material: PlaneStressMaterial,
    displacement: np.ndarray,
    stiffness_nnz: int,
) -> dict[str, float | int | str]:
    outer_radius = as_float(cfg, "outer_radius")
    inner_radius = as_float(cfg, "inner_radius")
    pressure = as_float(cfg, "inner_pressure")
    center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float).reshape(2)
    uv = displacement.reshape((-1, 2))
    radii = np.linalg.norm(mesh.nodes - center, axis=1)
    outer_nodes = np.where(np.isclose(radii, outer_radius))[0]
    radial_displacements = []
    for node_id in outer_nodes:
        radial = (mesh.nodes[node_id] - center) / outer_radius
        radial_displacements.append(float(np.dot(uv[node_id], radial)))

    outer_mean = float(np.mean(radial_displacements))
    outer_exact = float(
        lame_plane_stress_displacement(
            outer_radius,
            inner_radius,
            outer_radius,
            pressure,
            material.young_modulus,
            material.poisson_ratio,
        )
    )
    return {
        "name": cfg.get("name", "public_as6_lame"),
        "element": cfg.get("element", "AS6"),
        "nodes": len(mesh.nodes),
        "elements": len(mesh.elements),
        "dofs": 2 * len(mesh.nodes),
        "stiffness_nnz": int(stiffness_nnz),
        "max_displacement": float(np.max(np.linalg.norm(uv, axis=1))),
        "outer_radial_displacement_mean": outer_mean,
        "outer_radial_displacement_exact": outer_exact,
        "outer_radial_displacement_error": abs(outer_mean - outer_exact) / abs(outer_exact),
    }


def write_summary(path: Path, cfg: dict[str, str], summary: dict[str, float | int | str]) -> None:
    lines = [
        "Public AS6 Lame annulus example",
        "",
        "Input",
        "-----",
    ]
    lines.extend(f"{key} = {value}" for key, value in sorted(cfg.items()))
    lines.extend(["", "Summary", "-------", format_summary(summary), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def format_summary(summary: dict[str, float | int | str]) -> str:
    lines = []
    for key, value in summary.items():
        if isinstance(value, float):
            lines.append(f"{key:36s}: {value:.6e}")
        else:
            lines.append(f"{key:36s}: {value}")
    return "\n".join(lines)


def write_nodal_csv(path: Path, mesh, displacement: np.ndarray, reactions: np.ndarray) -> None:
    uv = displacement.reshape((-1, 2))
    rr = reactions.reshape((-1, 2))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["node", "x", "y", "ux", "uy", "rx", "ry"])
        for i, xy in enumerate(mesh.nodes):
            writer.writerow([i + 1, xy[0], xy[1], uv[i, 0], uv[i, 1], rr[i, 0], rr[i, 1]])


def write_element_csv(path: Path, mesh, results: dict[str, np.ndarray]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["element", "type", "nodes", "ex", "ey", "gxy", "sx", "sy", "txy", "von_mises"])
        for i, conn in enumerate(mesh.elements):
            strain = results["strain"][i]
            stress = results["stress"][i]
            writer.writerow(
                [
                    i + 1,
                    mesh.element_type,
                    " ".join(str(int(node) + 1) for node in conn),
                    strain[0],
                    strain[1],
                    strain[2],
                    stress[0],
                    stress[1],
                    stress[2],
                    results["von_mises"][i],
                ]
            )


def draw_mesh(mesh, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 5.0), constrained_layout=True)
    draw_mesh_lines(ax, mesh, displacement=None)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{mesh.element_type} mesh")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def draw_deformed_mesh(mesh, displacement: np.ndarray, path: Path) -> None:
    uv = displacement.reshape((-1, 2))
    span = float(np.ptp(mesh.nodes[:, 0]) + np.ptp(mesh.nodes[:, 1]))
    umax = float(np.max(np.linalg.norm(uv, axis=1)))
    scale = 0.08 * span / umax if umax > 0.0 else 1.0

    fig, ax = plt.subplots(figsize=(5.0, 5.0), constrained_layout=True)
    draw_mesh_lines(ax, mesh, displacement=None, color="#aaaaaa", linewidth=0.6)
    draw_mesh_lines(ax, mesh, displacement=scale * uv, color="#1f5ea8", linewidth=1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Deformed shape, scale = {scale:.3e}")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def draw_field_plots(
    mesh,
    displacement: np.ndarray,
    C: np.ndarray,
    output_dir: Path,
    stem: str,
) -> list[Path]:
    samples = sample_element_fields(mesh, displacement, C, samples_per_element=9)
    paths = [
        output_dir / f"{stem}_ux.png",
        output_dir / f"{stem}_uy.png",
        output_dir / f"{stem}_u_magnitude.png",
        output_dir / f"{stem}_von_mises.png",
    ]
    plot_field(
        mesh,
        samples["x"],
        samples["y"],
        samples["ux"],
        title="Nodal/interpolated displacement $u_x$",
        colorbar_label="$u_x$",
        path=paths[0],
        cmap="coolwarm",
    )
    plot_field(
        mesh,
        samples["x"],
        samples["y"],
        samples["uy"],
        title="Nodal/interpolated displacement $u_y$",
        colorbar_label="$u_y$",
        path=paths[1],
        cmap="coolwarm",
    )
    plot_field(
        mesh,
        samples["x"],
        samples["y"],
        samples["u_magnitude"],
        title="Displacement magnitude",
        colorbar_label=r"$|\mathbf{u}|$",
        path=paths[2],
        cmap="viridis",
    )
    plot_field(
        mesh,
        samples["x"],
        samples["y"],
        samples["von_mises"],
        title="von Mises stress",
        colorbar_label=r"$\sigma_{\mathrm{vm}}$",
        path=paths[3],
        cmap="magma",
    )
    return paths


def sample_element_fields(
    mesh,
    displacement: np.ndarray,
    C: np.ndarray,
    samples_per_element: int = 7,
) -> dict[str, np.ndarray]:
    """Sample displacement and stress fields for plotting.

    The same shape functions and B matrices used for stiffness assembly are
    reused here. For AS6, this corresponds to paper Eq. (eq:as6_shape_product)
    and Eq. (eq:trig_plate_Bi_matrix).
    """

    rows: list[tuple[float, float, float, float, float, float]] = []
    center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float).reshape(2)
    element_type = mesh.element_type.upper()
    grid01 = np.linspace(0.0, 1.0, samples_per_element)
    grid11 = np.linspace(-1.0, 1.0, samples_per_element)

    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        ue = displacement[element_dofs(conn, 2)]

        if element_type == "ANNULAR_SECTOR_TRIG":
            geometry = AnnularSectorTrigGeometry.from_nodes(center, coords)
            for r in grid01:
                for s in grid01:
                    N = annular_sector_trig_shape_functions(float(r), float(s), geometry.angle)
                    xy = N @ coords
                    uv = N @ ue.reshape((-1, 2))
                    B, _ = annular_sector_trig_B_matrix(float(r), float(s), geometry, coords)
                    stress = C @ (B @ ue)
                    rows.append((*xy, uv[0], uv[1], float(np.linalg.norm(uv)), float(von_mises_plane_stress(stress))))

        elif element_type == "ANNULAR_SECTOR":
            geometry = AnnularSectorGeometry.from_nodes(center, coords[0], coords[1], coords[2], coords[3])
            for r in grid01:
                for s in grid01:
                    N = annular_sector_shape_functions(float(r), float(s))
                    xy = annular_sector_physical_coordinates(float(r), float(s), geometry)
                    uv = N @ ue.reshape((-1, 2))
                    B, _ = annular_sector_B_matrix(float(r), float(s), geometry)
                    stress = C @ (B @ ue)
                    rows.append((*xy, uv[0], uv[1], float(np.linalg.norm(uv)), float(von_mises_plane_stress(stress))))

        elif element_type == "Q4":
            for xi in grid11:
                for eta in grid11:
                    N = q4_shape_functions(float(xi), float(eta))
                    xy = N @ coords
                    uv = N @ ue.reshape((-1, 2))
                    B, _ = q4_B_matrix(coords, float(xi), float(eta))
                    stress = C @ (B @ ue)
                    rows.append((*xy, uv[0], uv[1], float(np.linalg.norm(uv)), float(von_mises_plane_stress(stress))))
        else:
            raise ValueError(f"unsupported field plot mesh type: {mesh.element_type}")

    data = np.asarray(rows, dtype=float)
    data = unique_sample_points(data)
    return {
        "x": data[:, 0],
        "y": data[:, 1],
        "ux": data[:, 2],
        "uy": data[:, 3],
        "u_magnitude": data[:, 4],
        "von_mises": data[:, 5],
    }


def unique_sample_points(data: np.ndarray) -> np.ndarray:
    rounded_xy = np.round(data[:, :2], decimals=12)
    _, keep = np.unique(rounded_xy, axis=0, return_index=True)
    return data[np.sort(keep)]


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


def plot_field(
    mesh,
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    title: str,
    colorbar_label: str,
    path: Path,
    cmap: str,
) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 5.0), constrained_layout=True)
    triangulation = mtri.Triangulation(x, y)
    triangulation.set_mask(circular_domain_triangle_mask(mesh, triangulation, x, y))
    contour = ax.tricontourf(triangulation, values, levels=20, cmap=cmap)
    draw_mesh_lines(ax, mesh, displacement=None, color="#202020", linewidth=0.45)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    fig.colorbar(contour, ax=ax, label=colorbar_label)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def circular_domain_triangle_mask(mesh, triangulation, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mask plot triangles outside the annular sector used by the input file."""

    center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float).reshape(2)
    radii = np.linalg.norm(mesh.nodes - center, axis=1)
    inner_radius = float(np.min(radii))
    outer_radius = float(np.max(radii))
    theta_start = float(mesh.metadata.get("theta_start", -np.pi))
    theta_end = float(mesh.metadata.get("theta_end", np.pi))
    periodic = bool(mesh.metadata.get("periodic_angle", False))
    angle = theta_end - theta_start

    mask = []
    for triangle in triangulation.triangles:
        centroid = np.array([np.mean(x[triangle]), np.mean(y[triangle])], dtype=float)
        rel = centroid - center
        radius = float(np.linalg.norm(rel))
        outside_radius = radius < inner_radius - 1.0e-10 or radius > outer_radius + 1.0e-10
        outside_angle = False
        if not periodic and angle < 2.0 * np.pi - 1.0e-12:
            theta = float(np.arctan2(rel[1], rel[0]))
            while theta < theta_start:
                theta += 2.0 * np.pi
            outside_angle = theta < theta_start - 1.0e-10 or theta > theta_end + 1.0e-10
        mask.append(outside_radius or outside_angle)
    return np.asarray(mask, dtype=bool)


def draw_mesh_lines(ax, mesh, displacement=None, color="#333333", linewidth=0.8) -> None:
    nodes = mesh.nodes if displacement is None else mesh.nodes + displacement
    for conn in mesh.elements:
        if mesh.element_type.upper() == "ANNULAR_SECTOR_TRIG":
            center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float).reshape(2)
            geometry = AnnularSectorTrigGeometry.from_nodes(center, mesh.nodes[conn])
            draw_as6_element(ax, nodes[conn], geometry.angle, color, linewidth)
        elif mesh.element_type.upper() == "ANNULAR_SECTOR":
            center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float).reshape(2)
            geometry = AnnularSectorGeometry.from_nodes(center, mesh.nodes[conn][0], mesh.nodes[conn][1], mesh.nodes[conn][2], mesh.nodes[conn][3])
            draw_curved4_element(ax, nodes[conn], geometry, color, linewidth)
        else:
            pts = nodes[np.r_[conn, conn[0]]]
            ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=linewidth)


def draw_as6_element(ax, coords: np.ndarray, angle: float, color: str, linewidth: float) -> None:
    for r in (0.0, 1.0):
        pts = np.array([annular_sector_trig_shape_functions(r, s, angle) @ coords for s in np.linspace(0.0, 1.0, 30)])
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=linewidth)
    for s in (0.0, 0.5, 1.0):
        pts = np.array([annular_sector_trig_shape_functions(r, s, angle) @ coords for r in np.linspace(0.0, 1.0, 12)])
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=linewidth)


def draw_curved4_element(ax, coords: np.ndarray, geometry: AnnularSectorGeometry, color: str, linewidth: float) -> None:
    _ = geometry
    for edge in ((0, 1), (1, 2), (2, 3), (3, 0)):
        pts = coords[list(edge)]
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=linewidth)


def as_float(cfg: dict[str, str], key: str) -> float:
    try:
        return float(cfg[key.lower()])
    except KeyError as exc:
        raise KeyError(f"missing required input key: {key}") from exc


def as_int(cfg: dict[str, str], key: str) -> int:
    return int(round(as_float(cfg, key)))


if __name__ == "__main__":
    main()
