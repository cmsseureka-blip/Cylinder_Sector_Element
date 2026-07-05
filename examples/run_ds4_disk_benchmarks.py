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
    DiskSectorTrigGeometry,
    Mesh,
    PlaneStressMaterial,
    assemble_stiffness,
    disk_sector_trig_B_matrix,
    disk_sector_trig_area,
    disk_sector_trig_mesh,
    disk_sector_trig_shape_functions,
    disk_sector_trig_strain,
    solve_dirichlet,
)
from plate_element.elements import cst_strain  # noqa: E402
from plate_element.solver import element_dofs  # noqa: E402

OUT = ROOT / "output" / "ds4_disk_benchmarks"
TARGET_STRAIN = np.array([1.0e-3, -2.0e-4, 7.0e-4])
EXPANSION_ALPHA = 1.0e-3


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=210.0e9, poisson_ratio=0.30)

    patch_rows = [ds4_disk_patch_diagnostics(n, material) for n in (4, 8, 16)]
    write_csv(patch_rows, OUT / "ds4_disk_patch.csv")
    write_patch_table(patch_rows, OUT / "ds4_disk_patch_table.tex")
    draw_ds4_disk_mesh(disk_sector_trig_mesh(1.0, angular_divisions=8), OUT / "ds4_disk_patch_mesh.pdf")
    draw_ds4_disk_mesh(disk_sector_trig_mesh(1.0, angular_divisions=8), OUT / "ds4_disk_patch_mesh.png")

    geometry_rows = ds4_geometry_benchmark(material)
    write_csv(geometry_rows, OUT / "ds4_vs_t3_geometry.csv")
    write_geometry_table(geometry_rows, OUT / "ds4_vs_t3_geometry_table.tex")
    draw_ds4_vs_t3_geometry(OUT / "ds4_vs_t3_geometry.pdf")
    draw_ds4_vs_t3_geometry(OUT / "ds4_vs_t3_geometry.png")

    expansion_rows = [ds4_radial_expansion(n, material) for n in (4, 8, 16)]
    write_csv(expansion_rows, OUT / "ds4_radial_expansion.csv")
    write_radial_table(expansion_rows, OUT / "ds4_radial_expansion_table.tex")
    draw_radial_expansion(expansion_rows, material, OUT / "ds4_radial_expansion_profile.pdf")
    draw_radial_expansion(expansion_rows, material, OUT / "ds4_radial_expansion_profile.png")

    for row in patch_rows + geometry_rows + expansion_rows:
        print(row)


def ds4_disk_patch_diagnostics(n_theta: int, material: PlaneStressMaterial) -> dict[str, float | int | str]:
    mesh = disk_sector_trig_mesh(1.0, angular_divisions=n_theta)
    K = assemble_stiffness(mesh, material.D, thickness=1.0)
    exact = affine_displacement(mesh.nodes, TARGET_STRAIN).reshape(-1)

    boundary_nodes = sorted(int(i) for i in mesh.node_sets["outer"])
    fixed_dofs = np.array([dof for node in boundary_nodes for dof in (2 * node, 2 * node + 1)], dtype=int)
    free_dofs = complement_dofs(K.shape[0], fixed_dofs)

    residual = np.asarray(K @ exact, dtype=float)
    residual_scale = max(float(np.linalg.norm(residual)), 1.0)
    free_residual_norm = float(np.linalg.norm(residual[free_dofs]) / residual_scale)

    solved = exact.copy()
    if free_dofs.size:
        rhs = -K[free_dofs][:, fixed_dofs] @ exact[fixed_dofs]
        solved[free_dofs] = np.linalg.solve(K[free_dofs][:, free_dofs].toarray(), rhs)

    points, _ = unit_gauss(4)
    strain_errors = []
    min_detj = float("inf")
    center = np.asarray(mesh.metadata["center"], dtype=float)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = DiskSectorTrigGeometry.from_nodes(center, coords)
        ue = solved[element_dofs(conn, 2)]
        for r in points:
            for s in points:
                B, detj = disk_sector_trig_B_matrix(float(r), float(s), geometry, coords)
                strain = B @ ue
                min_detj = min(min_detj, detj)
                strain_errors.append(relative_norm(strain - TARGET_STRAIN, TARGET_STRAIN))

    kd = K.toarray()
    eigenvalues = np.linalg.eigvalsh(kd)
    zero_modes = int(np.sum(eigenvalues <= max(float(eigenvalues[-1]) * 1.0e-9, 1.0e-8)))
    translation_x = translation_mode(mesh.nodes, 0)
    translation_y = translation_mode(mesh.nodes, 1)
    rotation = rotation_mode(mesh.nodes)
    return {
        "case": "DS4 disk patch",
        "N_theta": n_theta,
        "nodes": len(mesh.nodes),
        "elements": len(mesh.elements),
        "free_dof": int(free_dofs.size),
        "min_detJ_q": min_detj,
        "free_residual": free_residual_norm,
        "nodal_error": relative_norm(solved - exact, exact),
        "strain_error": float(max(strain_errors)),
        "rigid_modes": zero_modes,
        "translation_energy": max(normalized_energy(kd, translation_x), normalized_energy(kd, translation_y)),
        "rotation_energy": normalized_energy(kd, rotation),
    }


def ds4_geometry_benchmark(material: PlaneStressMaterial) -> list[dict[str, float | int | str]]:
    phi = math.pi
    radius = 1.0
    ds4 = disk_sector_trig_mesh(radius, angular_divisions=1, theta_start=0.0, theta_end=phi)
    t3 = t3_two_chord_fan(radius, phi)
    exact_area = 0.5 * radius * radius * phi
    exact_energy = expansion_energy_exact(exact_area, material)

    rows = []
    for label, mesh, boundary in [
        ("DS4", ds4, "exact circular arc"),
        ("two T3 fan", t3, "two straight chords"),
    ]:
        area = mesh_area(mesh)
        energy = prescribed_expansion_energy(mesh, material)
        sagitta = 0.0 if label == "DS4" else radius * (1.0 - math.cos(phi / 4.0))
        rows.append(
            {
                "model": label,
                "nodes": len(mesh.nodes),
                "elements": len(mesh.elements),
                "boundary": boundary,
                "area_error": abs(area - exact_area) / exact_area,
                "sagitta_error": sagitta / radius,
                "energy_error": abs(energy - exact_energy) / exact_energy,
            }
        )
    return rows


def ds4_radial_expansion(n_theta: int, material: PlaneStressMaterial) -> dict[str, float | int | str]:
    radius = 1.0
    thickness = 1.0
    mesh = disk_sector_trig_mesh(radius, angular_divisions=n_theta)
    K = assemble_stiffness(mesh, material.D, thickness=thickness)
    prescribed = {}
    for node in mesh.node_sets["outer"]:
        node = int(node)
        x, y = mesh.nodes[node]
        prescribed[2 * node] = EXPANSION_ALPHA * x
        prescribed[2 * node + 1] = EXPANSION_ALPHA * y

    result = solve_dirichlet(K, np.zeros(2 * len(mesh.nodes)), prescribed)
    u = result.displacement
    points, weights = unit_gauss(5)

    eu_num = eu_den = 0.0
    eeps_num = eeps_den = 0.0
    min_detj = float("inf")
    center = np.asarray(mesh.metadata["center"], dtype=float)
    exact_strain = np.array([EXPANSION_ALPHA, EXPANSION_ALPHA, 0.0])
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = DiskSectorTrigGeometry.from_nodes(center, coords)
        ue = u[element_dofs(conn, 2)]
        for r, wr in zip(points, weights):
            for s, ws in zip(points, weights):
                B, detj = disk_sector_trig_B_matrix(float(r), float(s), geometry, coords)
                N = disk_sector_trig_shape_functions(float(r), float(s), geometry.angle)
                xy = N @ coords
                uh = N @ ue.reshape(-1, 2)
                exact_u = EXPANSION_ALPHA * xy
                weight = wr * ws * detj * thickness
                eu_num += weight * float(np.sum((uh - exact_u) ** 2))
                eu_den += weight * float(np.sum(exact_u**2))
                strain = B @ ue
                eeps_num += weight * float(np.sum((strain - exact_strain) ** 2))
                eeps_den += weight * float(np.sum(exact_strain**2))
                min_detj = min(min_detj, detj)

    energy = 0.5 * float(u @ (K @ u))
    exact_energy = expansion_energy_exact(math.pi * radius * radius, material, thickness)
    reaction = outer_radial_reaction(mesh, result.reactions)
    exact_reaction = expansion_boundary_reaction(radius, material, thickness)
    center_disp = float(np.linalg.norm(u[:2]))
    return {
        "case": "DS4 radial expansion",
        "N_theta": n_theta,
        "nodes": len(mesh.nodes),
        "elements": len(mesh.elements),
        "dof": 2 * len(mesh.nodes),
        "min_detJ_q": min_detj,
        "disp_l2_error": math.sqrt(eu_num / eu_den),
        "strain_l2_error": math.sqrt(eeps_num / eeps_den),
        "energy_error": abs(energy - exact_energy) / exact_energy,
        "reaction_error": abs(reaction - exact_reaction) / exact_reaction,
        "center_displacement": center_disp,
    }


def t3_two_chord_fan(radius: float, phi: float) -> Mesh:
    angles = np.array([0.0, 0.5 * phi, phi])
    nodes = [(0.0, 0.0)]
    for theta in angles:
        nodes.append((radius * math.cos(theta), radius * math.sin(theta)))
    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray([(0, 1, 2), (0, 2, 3)], dtype=int),
        element_type="CST",
        node_sets={"center": np.array([0], dtype=int), "outer": np.array([1, 2, 3], dtype=int)},
    )


def prescribed_expansion_energy(mesh: Mesh, material: PlaneStressMaterial) -> float:
    K = assemble_stiffness(mesh, material.D, thickness=1.0)
    u = (EXPANSION_ALPHA * mesh.nodes).reshape(-1)
    return 0.5 * float(u @ (K @ u))


def mesh_area(mesh: Mesh) -> float:
    if mesh.element_type.upper() == "DISK_SECTOR_TRIG":
        total = 0.0
        center = np.asarray(mesh.metadata["center"], dtype=float)
        for conn in mesh.elements:
            geometry = DiskSectorTrigGeometry.from_nodes(center, mesh.nodes[conn])
            total += disk_sector_trig_area(geometry)
        return total
    if mesh.element_type.upper() == "CST":
        total = 0.0
        for conn in mesh.elements:
            coords = mesh.nodes[conn]
            x = coords[:, 0]
            y = coords[:, 1]
            total += 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        return total
    raise ValueError(mesh.element_type)


def expansion_energy_exact(area: float, material: PlaneStressMaterial, thickness: float = 1.0) -> float:
    strain = np.array([EXPANSION_ALPHA, EXPANSION_ALPHA, 0.0])
    density = 0.5 * float(strain @ material.D @ strain)
    return density * area * thickness


def expansion_boundary_reaction(radius: float, material: PlaneStressMaterial, thickness: float = 1.0) -> float:
    strain = np.array([EXPANSION_ALPHA, EXPANSION_ALPHA, 0.0])
    stress = material.D @ strain
    return float(stress[0] * 2.0 * math.pi * radius * thickness)


def outer_radial_reaction(mesh: Mesh, reactions: np.ndarray) -> float:
    total = 0.0
    for node in mesh.node_sets["outer"]:
        node = int(node)
        xy = mesh.nodes[node]
        radius = float(np.linalg.norm(xy))
        if radius <= 0.0:
            continue
        radial = xy / radius
        total += float(np.dot(reactions[2 * node : 2 * node + 2], radial))
    return total


def affine_displacement(coords: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, gxy = strain
    x = coords[:, 0]
    y = coords[:, 1]
    return np.column_stack([exx * x + 0.5 * gxy * y, eyy * y + 0.5 * gxy * x])


def translation_mode(coords: np.ndarray, direction: int) -> np.ndarray:
    values = np.zeros((len(coords), 2), dtype=float)
    values[:, direction] = 1.0
    return values.reshape(-1)


def rotation_mode(coords: np.ndarray) -> np.ndarray:
    x = coords[:, 0]
    y = coords[:, 1]
    return np.column_stack([-y, x]).reshape(-1)


def normalized_energy(K: np.ndarray, u: np.ndarray) -> float:
    denom = max(float(np.linalg.eigvalsh(K).max() * (u @ u)), 1.0)
    return abs(float(u @ K @ u)) / denom


def complement_dofs(ndof: int, fixed_dofs: np.ndarray) -> np.ndarray:
    mask = np.ones(ndof, dtype=bool)
    mask[fixed_dofs] = False
    return np.nonzero(mask)[0]


def relative_norm(value: np.ndarray, reference: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(reference)), 1.0)
    return float(np.linalg.norm(value) / denom)


def unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def draw_ds4_disk_mesh(mesh: Mesh, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 4.2), constrained_layout=True)
    draw_mesh_curved(ax, mesh, face="#eaf4ff", edge="#2b6cb0")
    boundary = mesh.node_sets["outer"]
    ax.scatter(mesh.nodes[boundary, 0], mesh.nodes[boundary, 1], s=10, color="#2b6cb0", label="prescribed")
    ax.scatter(mesh.nodes[0, 0], mesh.nodes[0, 1], s=22, color="#c2410c", label="free center")
    ax.set_title("full disk patch assembled from DS4 sectors", fontsize=10)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    finish_axis(ax, margin=0.08)
    save_figure(fig, path)


def draw_ds4_vs_t3_geometry(path: Path) -> None:
    phi = math.pi
    ds4 = disk_sector_trig_mesh(1.0, angular_divisions=1, theta_start=0.0, theta_end=phi)
    t3 = t3_two_chord_fan(1.0, phi)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), constrained_layout=True)
    draw_mesh_curved(axes[0], ds4, face="#eaf4ff", edge="#2b6cb0")
    axes[0].set_title("DS4: exact circular arc", fontsize=10)
    draw_t3_mesh(axes[1], t3)
    theta = np.linspace(0.0, phi, 80)
    axes[1].plot(np.cos(theta), np.sin(theta), "--", color="#111111", lw=0.9, label="exact arc")
    axes[1].set_title("two T3 fan: chordal arc", fontsize=10)
    for ax in axes:
        ax.scatter([0.0], [0.0], s=18, color="#111111")
        finish_axis(ax, margin=0.08)
    save_figure(fig, path)


def draw_radial_expansion(rows: list[dict[str, float | int | str]], material: PlaneStressMaterial, path: Path) -> None:
    mesh = disk_sector_trig_mesh(1.0, angular_divisions=8)
    K = assemble_stiffness(mesh, material.D, thickness=1.0)
    prescribed = {}
    for node in mesh.node_sets["outer"]:
        node = int(node)
        prescribed[2 * node] = EXPANSION_ALPHA * mesh.nodes[node, 0]
        prescribed[2 * node + 1] = EXPANSION_ALPHA * mesh.nodes[node, 1]
    result = solve_dirichlet(K, np.zeros(2 * len(mesh.nodes)), prescribed)

    samples = sample_radial_displacement(mesh, result.displacement)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)
    draw_mesh_curved(axes[0], mesh, face="#eaf4ff", edge="#2b6cb0")
    deformed = Mesh(
        nodes=mesh.nodes + 120.0 * result.displacement.reshape(-1, 2),
        elements=mesh.elements,
        element_type=mesh.element_type,
        node_sets=mesh.node_sets,
        metadata=mesh.metadata,
    )
    draw_mesh_curved(axes[0], deformed, face="none", edge="#c2410c", linewidth=0.55)
    axes[0].set_title("DS4 radial expansion, N=8", fontsize=10)
    finish_axis(axes[0], margin=0.12)

    rr = np.linspace(0.0, 1.0, 100)
    axes[1].plot(rr, EXPANSION_ALPHA * rr, color="#111111", lw=1.0, label="exact")
    axes[1].scatter(samples[:, 0], samples[:, 1], s=10, color="#2b6cb0", label="DS4 samples")
    axes[1].set_xlabel(r"$R$")
    axes[1].set_ylabel(r"$u_R$")
    axes[1].set_title("radial displacement profile", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(True, color="#dddddd", lw=0.5)
    save_figure(fig, path)


def sample_radial_displacement(mesh: Mesh, displacement: np.ndarray) -> np.ndarray:
    points, _ = unit_gauss(4)
    samples = []
    center = np.asarray(mesh.metadata["center"], dtype=float)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = DiskSectorTrigGeometry.from_nodes(center, coords)
        ue = displacement[element_dofs(conn, 2)].reshape(-1, 2)
        for r in points:
            for s in points:
                N = disk_sector_trig_shape_functions(float(r), float(s), geometry.angle)
                xy = N @ coords
                radius = float(np.linalg.norm(xy))
                if radius <= 0.0:
                    continue
                radial = xy / radius
                uh = N @ ue
                samples.append((radius, float(np.dot(uh, radial))))
    return np.asarray(samples, dtype=float)


def draw_mesh_curved(ax, mesh: Mesh, face: str, edge: str, linewidth: float = 0.65) -> None:
    polys = []
    segments = []
    center = np.asarray(mesh.metadata.get("center", (0.0, 0.0)), dtype=float)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = DiskSectorTrigGeometry.from_nodes(center, coords)
        theta = np.linspace(geometry.theta_start, geometry.theta_end, 40)
        arc = np.column_stack([geometry.radius * np.cos(theta), geometry.radius * np.sin(theta)])
        poly = np.vstack([center, arc])
        polys.append(poly)
        closed = np.vstack([poly, poly[0]])
        segments.extend([closed[[i, i + 1]] for i in range(len(closed) - 1)])
    if face != "none":
        ax.add_collection(PolyCollection(polys, facecolors=face, edgecolors="none"))
    ax.add_collection(LineCollection(segments, colors=edge, linewidths=linewidth))


def draw_t3_mesh(ax, mesh: Mesh) -> None:
    polys = [mesh.nodes[conn] for conn in mesh.elements]
    segments = []
    for poly in polys:
        closed = np.vstack([poly, poly[0]])
        segments.extend([closed[[i, i + 1]] for i in range(len(closed) - 1)])
    ax.add_collection(PolyCollection(polys, facecolors="#f4f4f4", edgecolors="none"))
    ax.add_collection(LineCollection(segments, colors="#777777", linewidths=0.8))
    ax.plot(mesh.nodes[[1, 2, 3], 0], mesh.nodes[[1, 2, 3], 1], color="#c2410c", lw=1.2)


def finish_axis(ax, margin: float = 0.06) -> None:
    ax.set_aspect("equal")
    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    span = max(x1 - x0, y1 - y0, 1.0)
    pad = margin * span
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.axis("off")


def save_figure(fig, path: Path) -> None:
    dpi = 260 if path.suffix.lower() == ".png" else None
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_patch_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\hline",
        r"Mesh & $N_\theta$ & nodes & elems. & free DOF & $r_f$ & $e_\varepsilon$ & modes \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"disk & {int(row['N_theta'])} & {int(row['nodes'])} & {int(row['elements'])} & "
            f"{int(row['free_dof'])} & {sci(float(row['free_residual']))} & "
            f"{sci(float(row['strain_error']))} & {int(row['rigid_modes'])} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def write_geometry_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrlrrr}",
        r"\hline",
        r"Model & nodes & elems. & boundary & $e_A$ & $\delta_R/R_o$ & $e_U$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['model']} & {int(row['nodes'])} & {int(row['elements'])} & {row['boundary']} & "
            f"{sci(float(row['area_error']))} & {sci(float(row['sagitta_error']))} & "
            f"{sci(float(row['energy_error']))} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def write_radial_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\hline",
        r"Mesh & $N_\theta$ & DOF & $e_u$ & $e_\varepsilon$ & $e_U$ & $e_R$ & $\|u_c\|$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"DS4 disk & {int(row['N_theta'])} & {int(row['dof'])} & "
            f"{sci(float(row['disp_l2_error']))} & {sci(float(row['strain_l2_error']))} & "
            f"{sci(float(row['energy_error']))} & {sci(float(row['reaction_error']))} & "
            f"{sci(float(row['center_displacement']))} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def sci(value: float) -> str:
    if value == 0.0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / 10.0**exponent
    return rf"${mantissa:.3f}\times10^{{{exponent}}}$"


if __name__ == "__main__":
    main()
