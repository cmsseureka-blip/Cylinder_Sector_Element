from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    AnnularSectorTrigSolidGeometry,
    SolidMaterial,
    annular_sector_solid_mesh,
    annular_sector_trig_solid_mesh,
    assemble_stiffness,
    element_results,
    h8_annular_sector_solid_mesh,
    h20_annular_sector_solid_mesh,
)
from plate_element.sector import trig_angular_shape_functions  # noqa: E402


MeshFactory = Callable[..., object]


def main() -> None:
    out_dir = ROOT / "output" / "trig_sector_candidate"
    out_dir.mkdir(parents=True, exist_ok=True)

    material = SolidMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    rows = run_ablation(material)
    write_csv(rows, out_dir / "poly12_ablation_diagnostics.csv")
    write_latex(rows, out_dir / "poly12_ablation_diagnostics_table.tex")
    print_rows(rows)


def run_ablation(material: SolidMaterial) -> list[dict[str, object]]:
    params = dict(
        inner_radius=0.5,
        outer_radius=1.0,
        height=0.25,
        radial_divisions=1,
        angular_divisions=1,
        axial_divisions=1,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    target_strain = np.array([1.0e-3, -2.0e-4, 7.0e-4, 3.0e-4, -1.0e-4, 2.0e-4])

    rows: list[dict[str, object]] = []
    for name, basis, factory in (
        ("proposed8", "linear in s", annular_sector_solid_mesh),
        ("trig12", "trig {1,cos,sin}", annular_sector_trig_solid_mesh),
        ("H8", "standard trilinear", h8_annular_sector_solid_mesh),
        ("H20", "standard quadratic", h20_annular_sector_solid_mesh),
    ):
        mesh = factory(**params)
        K = assemble_stiffness(mesh, material.D).toarray()
        patch_error = standard_patch_error(mesh, material, target_strain)
        rows.append(
            diagnostics_row(
                name=name,
                basis=basis,
                nodes=np.asarray(mesh.nodes, dtype=float),
                K=K,
                patch_error=patch_error,
                coordinate_error=coordinate_reproduction_error(name, params),
            )
        )

    mesh = annular_sector_trig_solid_mesh(**params)
    coords = np.asarray(mesh.nodes[mesh.elements[0]], dtype=float)
    center = np.asarray(mesh.metadata["center"], dtype=float)
    geometry = AnnularSectorTrigSolidGeometry.from_nodes(center, coords)
    K_poly = poly12_exact_geometry_stiffness(geometry, material.D)
    patch_poly = poly12_patch_error(geometry, coords, target_strain)
    rows.insert(
        1,
        diagnostics_row(
            name="poly12",
            basis="quadratic in s",
            nodes=coords,
            K=K_poly,
            patch_error=patch_poly,
            coordinate_error=coordinate_reproduction_error("poly12", params),
        ),
    )
    return rows


def diagnostics_row(
    *,
    name: str,
    basis: str,
    nodes: np.ndarray,
    K: np.ndarray,
    patch_error: float,
    coordinate_error: float | None,
) -> dict[str, object]:
    eigvals = np.linalg.eigvalsh(0.5 * (K + K.T))
    eigmax = max(float(np.max(np.abs(eigvals))), 1.0)
    zero_modes = int(np.sum(np.abs(eigvals) <= 1.0e-8 * eigmax))
    translation_energy = max(
        normalized_energy(K, mode_vector(nodes, "tx")),
        normalized_energy(K, mode_vector(nodes, "ty")),
        normalized_energy(K, mode_vector(nodes, "tz")),
    )
    rotation_energy = max(
        normalized_energy(K, mode_vector(nodes, "rx")),
        normalized_energy(K, mode_vector(nodes, "ry")),
        normalized_energy(K, mode_vector(nodes, "rz")),
    )
    return {
        "element": name,
        "basis": basis,
        "nodes": int(len(nodes)),
        "dof": int(3 * len(nodes)),
        "coordinate_error": coordinate_error,
        "zero_modes": zero_modes,
        "translation_energy": translation_energy,
        "rotation_energy": rotation_energy,
        "patch_error": patch_error,
    }


def poly_angular_shape_functions(s: float) -> np.ndarray:
    ss = float(s)
    return np.array(
        [
            2.0 * (ss - 0.5) * (ss - 1.0),
            4.0 * ss * (1.0 - ss),
            2.0 * ss * (ss - 0.5),
        ],
        dtype=float,
    )


def poly_angular_shape_derivatives(s: float) -> np.ndarray:
    ss = float(s)
    return np.array([4.0 * ss - 3.0, 4.0 - 8.0 * ss, 4.0 * ss - 1.0], dtype=float)


def poly12_shape_gradients(r: float, s: float, t: float) -> np.ndarray:
    rr = float(r)
    tt = float(t)
    psi = poly_angular_shape_functions(s)
    dpsi = poly_angular_shape_derivatives(s)
    n2 = np.array(
        [
            (1.0 - rr) * psi[0],
            rr * psi[0],
            (1.0 - rr) * psi[1],
            rr * psi[1],
            (1.0 - rr) * psi[2],
            rr * psi[2],
        ],
        dtype=float,
    )
    dn2_dr = np.array([-psi[0], psi[0], -psi[1], psi[1], -psi[2], psi[2]], dtype=float)
    dn2_ds = np.array(
        [
            (1.0 - rr) * dpsi[0],
            rr * dpsi[0],
            (1.0 - rr) * dpsi[1],
            rr * dpsi[1],
            (1.0 - rr) * dpsi[2],
            rr * dpsi[2],
        ],
        dtype=float,
    )

    gradients = np.zeros((3, 12), dtype=float)
    gradients[0, :6] = (1.0 - tt) * dn2_dr
    gradients[0, 6:] = tt * dn2_dr
    gradients[1, :6] = (1.0 - tt) * dn2_ds
    gradients[1, 6:] = tt * dn2_ds
    gradients[2, :6] = -n2
    gradients[2, 6:] = n2
    return gradients


def exact_circular_jacobian(
    r: float,
    s: float,
    geometry: AnnularSectorTrigSolidGeometry,
) -> tuple[np.ndarray, float]:
    radius = geometry.inner_radius + (geometry.outer_radius - geometry.inner_radius) * float(r)
    theta = geometry.theta_start + geometry.angle * float(s)
    h_R = geometry.outer_radius - geometry.inner_radius
    phi = geometry.angle
    h_z = geometry.height
    J = np.array(
        [
            [h_R * np.cos(theta), -radius * phi * np.sin(theta), 0.0],
            [h_R * np.sin(theta), radius * phi * np.cos(theta), 0.0],
            [0.0, 0.0, h_z],
        ],
        dtype=float,
    )
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError("exact circular mapping has non-positive Jacobian")
    return J, detJ


def poly12_exact_geometry_B_matrix(
    r: float,
    s: float,
    t: float,
    geometry: AnnularSectorTrigSolidGeometry,
) -> tuple[np.ndarray, float]:
    J, detJ = exact_circular_jacobian(r, s, geometry)
    dN_dnatural = poly12_shape_gradients(r, s, t)
    dN_dxyz = np.linalg.solve(J.T, dN_dnatural)

    B = np.zeros((6, 36), dtype=float)
    B[0, 0::3] = dN_dxyz[0]
    B[1, 1::3] = dN_dxyz[1]
    B[2, 2::3] = dN_dxyz[2]
    B[3, 0::3] = dN_dxyz[1]
    B[3, 1::3] = dN_dxyz[0]
    B[4, 1::3] = dN_dxyz[2]
    B[4, 2::3] = dN_dxyz[1]
    B[5, 0::3] = dN_dxyz[2]
    B[5, 2::3] = dN_dxyz[0]
    return B, detJ


def poly12_exact_geometry_stiffness(
    geometry: AnnularSectorTrigSolidGeometry,
    D: np.ndarray,
    quadrature_order: int = 4,
) -> np.ndarray:
    points, weights = leggauss(quadrature_order)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    K = np.zeros((36, 36), dtype=float)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            for t, wt in zip(points, weights):
                B, detJ = poly12_exact_geometry_B_matrix(float(r), float(s), float(t), geometry)
                K += wr * ws * wt * detJ * (B.T @ D @ B)
    return K


def standard_patch_error(mesh, material: SolidMaterial, target_strain: np.ndarray) -> float:
    displacement = constant_strain_displacement(np.asarray(mesh.nodes, dtype=float), target_strain)
    computed = element_results(mesh, displacement.reshape(-1), material.D)["strain"][0]
    return float(
        np.linalg.norm(computed - target_strain)
        / max(1.0e-30, np.linalg.norm(target_strain))
    )


def poly12_patch_error(
    geometry: AnnularSectorTrigSolidGeometry,
    coords: np.ndarray,
    target_strain: np.ndarray,
) -> float:
    displacement = constant_strain_displacement(coords, target_strain).reshape(-1)
    points, _ = leggauss(3)
    points = 0.5 * (points + 1.0)
    errors = []
    for r in points:
        for s in points:
            for t in points:
                B, _ = poly12_exact_geometry_B_matrix(float(r), float(s), float(t), geometry)
                strain = B @ displacement
                errors.append(np.linalg.norm(strain - target_strain))
    return float(max(errors) / max(1.0e-30, np.linalg.norm(target_strain)))


def coordinate_reproduction_error(name: str, params: dict) -> float | None:
    if name in {"H8", "H20"}:
        return None
    theta_start = float(params["theta_start"])
    theta_end = float(params["theta_end"])
    angle = theta_end - theta_start
    theta_nodes = np.array([theta_start, theta_start + 0.5 * angle, theta_end], dtype=float)
    samples = np.linspace(0.0, 1.0, 401)
    max_error = 0.0
    for s in samples:
        theta = theta_start + angle * s
        exact = np.array([np.cos(theta), np.sin(theta)])
        if name == "proposed8":
            interp = (1.0 - s) * np.array([np.cos(theta_start), np.sin(theta_start)])
            interp += s * np.array([np.cos(theta_end), np.sin(theta_end)])
        elif name == "poly12":
            psi = poly_angular_shape_functions(float(s))
            interp = np.array([psi @ np.cos(theta_nodes), psi @ np.sin(theta_nodes)])
        elif name == "trig12":
            psi = trig_angular_shape_functions(float(s), angle)
            interp = np.array([psi @ np.cos(theta_nodes), psi @ np.sin(theta_nodes)])
        else:
            raise ValueError(f"unsupported coordinate-reproduction element: {name}")
        max_error = max(max_error, float(np.linalg.norm(interp - exact)))
    return max_error


def mode_vector(nodes: np.ndarray, mode: str) -> np.ndarray:
    xyz = np.asarray(nodes, dtype=float)
    u = np.zeros_like(xyz)
    if mode == "tx":
        u[:, 0] = 1.0
    elif mode == "ty":
        u[:, 1] = 1.0
    elif mode == "tz":
        u[:, 2] = 1.0
    elif mode == "rx":
        u[:, 1] = -xyz[:, 2]
        u[:, 2] = xyz[:, 1]
    elif mode == "ry":
        u[:, 0] = xyz[:, 2]
        u[:, 2] = -xyz[:, 0]
    elif mode == "rz":
        u[:, 0] = -xyz[:, 1]
        u[:, 1] = xyz[:, 0]
    else:
        raise ValueError(f"unknown mode: {mode}")
    return u.reshape(-1)


def normalized_energy(K: np.ndarray, d: np.ndarray) -> float:
    symmetric = 0.5 * (K + K.T)
    eigmax = max(float(np.max(np.abs(np.linalg.eigvalsh(symmetric)))), 1.0)
    denominator = eigmax * max(float(d @ d), 1.0)
    return abs(float(d @ (K @ d))) / denominator


def constant_strain_displacement(nodes: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, ezz, gxy, gyz, gzx = strain
    xyz = np.asarray(nodes, dtype=float)
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    u = np.zeros_like(xyz)
    u[:, 0] = exx * x + 0.5 * gxy * y + 0.5 * gzx * z
    u[:, 1] = eyy * y + 0.5 * gxy * x + 0.5 * gyz * z
    u[:, 2] = ezz * z + 0.5 * gyz * y + 0.5 * gzx * x
    return u


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_latex(rows: list[dict[str, object]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\hline",
        (
            r"Element & Angular basis & DOF & $e_{circ}$ & "
            r"Zero eig. & $\widehat{E}_{rot}$ & $e_{patch}$ \\"
        ),
        r"\hline",
    ]
    for row in rows:
        coordinate_error = row["coordinate_error"]
        coord_text = "--" if coordinate_error is None else f"{float(coordinate_error):.3e}"
        lines.append(
            " & ".join(
                [
                    str(row["element"]),
                    latex_basis_label(str(row["element"])),
                    str(int(row["dof"])),
                    coord_text,
                    str(int(row["zero_modes"])),
                    f"{float(row['rotation_energy']):.3e}",
                    f"{float(row['patch_error']):.3e}",
                ]
            )
            + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def latex_basis_label(element: str) -> str:
    labels = {
        "proposed8": r"$P_1(s)$",
        "poly12": r"$P_2(s)$",
        "trig12": r"$\{1,\cos\theta,\sin\theta\}$",
        "H8": "standard H8",
        "H20": "standard H20",
    }
    return labels[element]


def print_rows(rows: list[dict[str, object]]) -> None:
    print("Angular-basis ablation diagnostics")
    print("element    dof  e_circ      zero  E_rot       e_patch")
    for row in rows:
        coordinate_error = row["coordinate_error"]
        coord_text = "--" if coordinate_error is None else f"{float(coordinate_error):.3e}"
        print(
            f"{row['element']:<9} {int(row['dof']):>4d} {coord_text:>10} "
            f"{int(row['zero_modes']):>5d} {float(row['rotation_energy']):>10.3e} "
            f"{float(row['patch_error']):>10.3e}"
        )


if __name__ == "__main__":
    main()
