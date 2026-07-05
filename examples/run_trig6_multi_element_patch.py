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
    AnnularSectorTrigGeometry,
    PlaneStressMaterial,
    annular_sector_trig_mesh,
    annular_sector_trig_strain,
    assemble_stiffness,
)
from plate_element.solver import element_dofs  # noqa: E402

OUT = ROOT / "output" / "trig2d_transition"
TARGET_STRAIN = np.array([1.0e-3, -2.0e-4, 7.0e-4])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    mesh = annular_sector_trig_mesh(
        inner_radius=0.5,
        outer_radius=1.0,
        radial_divisions=3,
        angular_divisions=4,
        theta_start=0.0,
        theta_end=0.5 * math.pi,
    )
    row = patch_diagnostics(mesh, material)
    write_csv([row], OUT / "trig6_multi_element_patch.csv")
    write_table([row], OUT / "trig6_multi_element_patch_table.tex")
    draw_patch_mesh(mesh, OUT / "trig6_multi_element_patch_mesh.pdf")
    draw_patch_mesh(mesh, OUT / "trig6_multi_element_patch_mesh.png")
    print(row)


def patch_diagnostics(mesh, material: PlaneStressMaterial) -> dict[str, float | int | str]:
    K = assemble_stiffness(mesh, material.D, thickness=1.0)
    ndof = K.shape[0]
    exact = affine_displacement(mesh.nodes, TARGET_STRAIN).reshape(-1)

    boundary_nodes = sorted(
        set(int(i) for name in ("inner", "outer", "theta_start", "theta_end") for i in mesh.node_sets[name])
    )
    fixed_dofs = np.array([dof for node in boundary_nodes for dof in (2 * node, 2 * node + 1)], dtype=int)
    mask = np.ones(ndof, dtype=bool)
    mask[fixed_dofs] = False
    free_dofs = np.nonzero(mask)[0]

    residual = np.asarray(K @ exact, dtype=float)
    free_residual = residual[free_dofs]
    residual_scale = max(float(np.linalg.norm(residual)), 1.0)
    free_residual_norm = float(np.linalg.norm(free_residual) / residual_scale)

    # The affine field should already satisfy the homogeneous equilibrium equations
    # at unconstrained nodes. Solving is therefore a useful independent check.
    solved = exact.copy()
    if free_dofs.size:
        rhs = -K[free_dofs][:, fixed_dofs] @ exact[fixed_dofs]
        solved[free_dofs] = np.linalg.solve(K[free_dofs][:, free_dofs].toarray(), rhs)
    nodal_error = relative_norm(solved - exact, exact)

    points, _ = unit_gauss(4)
    strain_errors = []
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geometry = AnnularSectorTrigGeometry.from_nodes(np.zeros(2), coords)
        ue = solved[element_dofs(conn, 2)]
        for r in points:
            for s in points:
                strain = annular_sector_trig_strain(float(r), float(s), geometry, coords, ue)
                strain_errors.append(relative_norm(strain - TARGET_STRAIN, TARGET_STRAIN))

    Kd = K.toarray()
    rotation = rotation_mode(mesh.nodes)
    translation_x = translation_mode(mesh.nodes, 0)
    translation_y = translation_mode(mesh.nodes, 1)
    return {
        "case": "AS6 patch",
        "nodes": len(mesh.nodes),
        "elements": len(mesh.elements),
        "free_dof": int(free_dofs.size),
        "free_residual": free_residual_norm,
        "nodal_error": nodal_error,
        "strain_error": float(max(strain_errors)),
        "translation_energy": max(normalized_energy(Kd, translation_x), normalized_energy(Kd, translation_y)),
        "rotation_energy": normalized_energy(Kd, rotation),
    }


def affine_displacement(coords: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, gxy = strain
    x = coords[:, 0]
    y = coords[:, 1]
    return np.column_stack([exx * x + 0.5 * gxy * y, eyy * y + 0.5 * gxy * x])


def rotation_mode(coords: np.ndarray) -> np.ndarray:
    x = coords[:, 0]
    y = coords[:, 1]
    return np.column_stack([-y, x]).reshape(-1)


def translation_mode(coords: np.ndarray, direction: int) -> np.ndarray:
    values = np.zeros((len(coords), 2), dtype=float)
    values[:, direction] = 1.0
    return values.reshape(-1)


def normalized_energy(K: np.ndarray, u: np.ndarray) -> float:
    denom = max(float(np.linalg.eigvalsh(K).max() * (u @ u)), 1.0)
    return abs(float(u @ K @ u)) / denom


def relative_norm(value: np.ndarray, reference: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(reference)), 1.0)
    return float(np.linalg.norm(value) / denom)


def unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def draw_patch_mesh(mesh, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 4.0), constrained_layout=True)
    polys = []
    segments = []
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        geom = AnnularSectorTrigGeometry.from_nodes(np.zeros(2), coords)
        poly = np.vstack(
            [
                arc_points(geom.inner_radius, geom.theta_start, geom.theta_end),
                arc_points(geom.outer_radius, geom.theta_end, geom.theta_start),
            ]
        )
        polys.append(poly)
        closed = np.vstack([poly, poly[0]])
        segments.extend([closed[[i, i + 1]] for i in range(len(closed) - 1)])
    boundary = sorted(
        set(int(i) for name in ("inner", "outer", "theta_start", "theta_end") for i in mesh.node_sets[name])
    )
    interior = [i for i in range(len(mesh.nodes)) if i not in set(boundary)]
    ax.add_collection(PolyCollection(polys, facecolors="#eef6ff", edgecolors="none"))
    ax.add_collection(LineCollection(segments, colors="#3f3f3f", linewidths=0.6))
    ax.scatter(mesh.nodes[boundary, 0], mesh.nodes[boundary, 1], s=12, color="#2f6db3", label="prescribed")
    ax.scatter(mesh.nodes[interior, 0], mesh.nodes[interior, 1], s=12, color="#c44e52", label="free")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_title("multi-element AS6 patch")
    fig.savefig(path, bbox_inches="tight", dpi=240 if path.suffix.lower() == ".png" else None)
    plt.close(fig)


def arc_points(radius: float, theta0: float, theta1: float, n: int = 24) -> np.ndarray:
    theta = np.linspace(theta0, theta1, n)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l r r r r r r r}",
        r"\hline",
        (
            r"Case & nodes & elems. & free DOF & $r_f$ & $e_u$ & "
            r"$e_{\varepsilon}$ & $\widehat{E}_{rot}$ \\"
        ),
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['case']} & {int(row['nodes'])} & {int(row['elements'])} & {int(row['free_dof'])} & "
            f"{sci(float(row['free_residual']))} & {sci(float(row['nodal_error']))} & "
            f"{sci(float(row['strain_error']))} & {sci(float(row['rotation_energy']))} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def sci(value: float) -> str:
    if value == 0.0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / 10.0**exponent
    return rf"${mantissa:.3f}\times10^{{{exponent}}}$"


if __name__ == "__main__":
    main()
