from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from plate_element.material import PlaneStressMaterial  # noqa: E402
from plate_element.sector import (  # noqa: E402
    trig_angular_shape_derivatives,
    trig_angular_shape_functions,
)

OUT_DIR = ROOT / "output" / "as6_generalized_limits"
THICKNESS = 1.0
STRAIN_TARGET = np.array([1.0e-3, -3.0e-4, 5.0e-4], dtype=float)


@dataclass(frozen=True)
class TwoArcSectorGeometry:
    name: str
    inner_center: tuple[float, float]
    outer_center: tuple[float, float]
    inner_radius: float
    outer_radius: float
    theta_start: float
    theta_end: float

    @property
    def angle(self) -> float:
        return self.theta_end - self.theta_start

    @property
    def inner_c(self) -> np.ndarray:
        return np.asarray(self.inner_center, dtype=float)

    @property
    def outer_c(self) -> np.ndarray:
        return np.asarray(self.outer_center, dtype=float)

    @property
    def theta_nodes(self) -> np.ndarray:
        return np.array(
            [
                self.theta_start,
                0.5 * (self.theta_start + self.theta_end),
                self.theta_end,
            ],
            dtype=float,
        )

    @property
    def nodes(self) -> np.ndarray:
        pts: list[np.ndarray] = []
        for theta in self.theta_nodes:
            direction = np.array([math.cos(theta), math.sin(theta)], dtype=float)
            pts.append(self.inner_c + self.inner_radius * direction)
            pts.append(self.outer_c + self.outer_radius * direction)
        return np.asarray(pts, dtype=float)

    def exact_inner(self, s: float) -> np.ndarray:
        theta = self.theta_start + self.angle * float(s)
        return self.inner_c + self.inner_radius * np.array([math.cos(theta), math.sin(theta)])

    def exact_outer(self, s: float) -> np.ndarray:
        theta = self.theta_start + self.angle * float(s)
        return self.outer_c + self.outer_radius * np.array([math.cos(theta), math.sin(theta)])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.3)

    cases = [
        TwoArcSectorGeometry(
            name="concentric_90deg",
            inner_center=(0.0, 0.0),
            outer_center=(0.0, 0.0),
            inner_radius=1.0,
            outer_radius=2.0,
            theta_start=0.0,
            theta_end=0.5 * math.pi,
        ),
        TwoArcSectorGeometry(
            name="eccentric_two_arc",
            inner_center=(0.0, 0.0),
            outer_center=(0.22, -0.16),
            inner_radius=1.0,
            outer_radius=2.0,
            theta_start=math.radians(10.0),
            theta_end=math.radians(125.0),
        ),
    ]
    cases.extend(straight_limit_cases(length=2.0, width=0.35, radii=(20.0, 200.0, 2000.0)))

    rows = [diagnose_case(case, material.D) for case in cases]
    write_csv(rows, OUT_DIR / "as6_generalized_geometry_diagnostics.csv")
    write_latex(rows, OUT_DIR / "as6_generalized_geometry_diagnostics.tex")
    write_markdown(rows, OUT_DIR / "as6_generalized_geometry_diagnostics.md")
    draw_geometries(cases, OUT_DIR / "as6_generalized_geometry_examples.png")
    draw_straight_limit(rows, OUT_DIR / "as6_straight_limit_scaling.png")

    print_summary(rows)


def straight_limit_cases(
    *,
    length: float,
    width: float,
    radii: tuple[float, ...],
) -> list[TwoArcSectorGeometry]:
    cases: list[TwoArcSectorGeometry] = []
    for radius in radii:
        angle = length / radius
        cases.append(
            TwoArcSectorGeometry(
                name=f"straight_limit_R{radius:g}",
                inner_center=(0.0, -radius),
                outer_center=(0.0, -radius),
                inner_radius=radius,
                outer_radius=radius + width,
                theta_start=0.5 * math.pi - 0.5 * angle,
                theta_end=0.5 * math.pi + 0.5 * angle,
            )
        )
    return cases


def diagnose_case(geometry: TwoArcSectorGeometry, C: np.ndarray) -> dict[str, float | str]:
    K, det_values, strain_errors = stiffness_and_patch_errors(geometry, C)
    nodes = geometry.nodes
    rotation = rigid_rotation(nodes)
    rigid_energy = normalized_energy(K, rotation)
    boundary_error = circular_boundary_error(geometry)
    chord_error = chord_sagitta_error(geometry)
    cond = angular_reproduction_condition(geometry)
    area = integrate_area(geometry)

    return {
        "case": geometry.name,
        "angle_deg": math.degrees(geometry.angle),
        "inner_radius": geometry.inner_radius,
        "outer_radius": geometry.outer_radius,
        "center_offset": float(np.linalg.norm(geometry.outer_c - geometry.inner_c)),
        "area": area,
        "min_detJ": float(np.min(det_values)),
        "max_detJ": float(np.max(det_values)),
        "detJ_ratio": float(np.min(det_values) / np.max(det_values)),
        "boundary_error": boundary_error,
        "chord_sagitta": chord_error,
        "basis_condition": cond,
        "rigid_rotation_energy": rigid_energy,
        "patch_strain_error": float(np.max(strain_errors)),
    }


def shape_functions(r: float | np.ndarray, s: float | np.ndarray, angle: float) -> np.ndarray:
    rr = np.asarray(r, dtype=float)
    psi = trig_angular_shape_functions(s, angle)
    l_inner = 1.0 - rr
    l_outer = rr
    return np.stack(
        [
            l_inner * psi[..., 0],
            l_outer * psi[..., 0],
            l_inner * psi[..., 1],
            l_outer * psi[..., 1],
            l_inner * psi[..., 2],
            l_outer * psi[..., 2],
        ],
        axis=-1,
    )


def shape_gradients(r: float, s: float, angle: float) -> np.ndarray:
    rr = float(r)
    psi = trig_angular_shape_functions(float(s), angle).reshape(3)
    dpsi = trig_angular_shape_derivatives(float(s), angle)
    return np.array(
        [
            [-psi[0], psi[0], -psi[1], psi[1], -psi[2], psi[2]],
            [
                (1.0 - rr) * dpsi[0],
                rr * dpsi[0],
                (1.0 - rr) * dpsi[1],
                rr * dpsi[1],
                (1.0 - rr) * dpsi[2],
                rr * dpsi[2],
            ],
        ],
        dtype=float,
    )


def physical_point(geometry: TwoArcSectorGeometry, r: float, s: float) -> np.ndarray:
    return shape_functions(r, s, geometry.angle) @ geometry.nodes


def B_matrix(
    geometry: TwoArcSectorGeometry,
    r: float,
    s: float,
) -> tuple[np.ndarray, float]:
    dN_dnatural = shape_gradients(r, s, geometry.angle)
    J = geometry.nodes.T @ dN_dnatural.T
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise ValueError(f"{geometry.name}: non-positive Jacobian det={detJ:g}")
    dN_dxy = np.linalg.solve(J.T, dN_dnatural)
    B = np.zeros((3, 12), dtype=float)
    B[0, 0::2] = dN_dxy[0]
    B[1, 1::2] = dN_dxy[1]
    B[2, 0::2] = dN_dxy[1]
    B[2, 1::2] = dN_dxy[0]
    return B, detJ


def stiffness_and_patch_errors(
    geometry: TwoArcSectorGeometry,
    C: np.ndarray,
    *,
    order: int = 5,
) -> tuple[np.ndarray, list[float], list[float]]:
    points, weights = unit_gauss(order)
    K = np.zeros((12, 12), dtype=float)
    det_values: list[float] = []
    strain_errors: list[float] = []
    patch_u = affine_displacement(geometry.nodes, STRAIN_TARGET)
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            B, detJ = B_matrix(geometry, float(r), float(s))
            det_values.append(detJ)
            K += THICKNESS * wr * ws * detJ * (B.T @ C @ B)
            strain_errors.append(relative_norm(B @ patch_u - STRAIN_TARGET, STRAIN_TARGET))
    return K, det_values, strain_errors


def integrate_area(geometry: TwoArcSectorGeometry, *, order: int = 7) -> float:
    points, weights = unit_gauss(order)
    area = 0.0
    for r, wr in zip(points, weights):
        for s, ws in zip(points, weights):
            _, detJ = B_matrix(geometry, float(r), float(s))
            area += wr * ws * detJ
    return float(area)


def affine_displacement(nodes: np.ndarray, strain: np.ndarray) -> np.ndarray:
    ex, ey, gxy = strain
    A = np.array([[ex, 0.5 * gxy], [0.5 * gxy, ey]], dtype=float)
    return (nodes @ A.T).reshape(-1)


def rigid_rotation(nodes: np.ndarray) -> np.ndarray:
    u = np.column_stack([-nodes[:, 1], nodes[:, 0]])
    return u.reshape(-1)


def normalized_energy(K: np.ndarray, displacement: np.ndarray) -> float:
    numerator = abs(float(displacement @ (K @ displacement)))
    eigmax = float(np.max(np.abs(np.linalg.eigvalsh(K))))
    denominator = eigmax * float(displacement @ displacement)
    return numerator / denominator


def relative_norm(value: np.ndarray, reference: np.ndarray) -> float:
    denom = float(np.linalg.norm(reference))
    if denom == 0.0:
        return float(np.linalg.norm(value))
    return float(np.linalg.norm(value) / denom)


def circular_boundary_error(geometry: TwoArcSectorGeometry) -> float:
    errors: list[float] = []
    for s in np.linspace(0.0, 1.0, 101):
        errors.append(float(np.linalg.norm(physical_point(geometry, 0.0, s) - geometry.exact_inner(s))))
        errors.append(float(np.linalg.norm(physical_point(geometry, 1.0, s) - geometry.exact_outer(s))))
    scale = max(1.0, geometry.inner_radius, geometry.outer_radius)
    return float(max(errors) / scale)


def chord_sagitta_error(geometry: TwoArcSectorGeometry) -> float:
    errors: list[float] = []
    for radial, exact in [(0.0, geometry.exact_inner), (1.0, geometry.exact_outer)]:
        start = physical_point(geometry, radial, 0.0)
        end = physical_point(geometry, radial, 1.0)
        chord = end - start
        chord_norm = float(np.linalg.norm(chord))
        if chord_norm == 0.0:
            continue
        for s in np.linspace(0.0, 1.0, 101):
            point = exact(float(s))
            errors.append(abs(float(np.cross(chord, point - start))) / chord_norm)
    scale = max(1.0, geometry.inner_radius, geometry.outer_radius)
    return float(max(errors) / scale)


def angular_reproduction_condition(geometry: TwoArcSectorGeometry) -> float:
    theta = geometry.theta_nodes
    matrix = np.column_stack([np.ones(3), np.cos(theta), np.sin(theta)])
    return float(np.linalg.cond(matrix))


def unit_gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = leggauss(order)
    return 0.5 * (points + 1.0), 0.5 * weights


def write_csv(rows: list[dict[str, float | str]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_latex(rows: list[dict[str, float | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Case & $\phi$ (deg.) & $\min J/\max J$ & $e_\Gamma$ & $e_{\mathrm{chord}}$ & $E_{\mathrm{rot}}$ & $e_{\mathrm{patch}}$ \\",
        r"\midrule",
    ]
    for row in rows:
        escaped_case = str(row["case"]).replace("_", r"\_")
        lines.append(
            f"{escaped_case} & "
            f"{float(row['angle_deg']):.3g} & "
            f"{float(row['detJ_ratio']):.3e} & "
            f"{float(row['boundary_error']):.3e} & "
            f"{float(row['chord_sagitta']):.3e} & "
            f"{float(row['rigid_rotation_energy']):.3e} & "
            f"{float(row['patch_strain_error']):.3e} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def write_markdown(rows: list[dict[str, float | str]], path: Path) -> None:
    lines = [
        "# AS6 generalized geometry-limit diagnostics",
        "",
        "| case | angle deg | minJ/maxJ | boundary error | chord sagitta | basis cond | rigid energy | patch error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['case']} | {float(row['angle_deg']):.4g} | {float(row['detJ_ratio']):.3e} | "
            f"{float(row['boundary_error']):.3e} | {float(row['chord_sagitta']):.3e} | "
            f"{float(row['basis_condition']):.3e} | {float(row['rigid_rotation_energy']):.3e} | "
            f"{float(row['patch_strain_error']):.3e} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


def draw_geometries(cases: list[TwoArcSectorGeometry], path: Path) -> None:
    fig, axes = plt.subplots(1, len(cases), figsize=(4.1 * len(cases), 3.6), constrained_layout=True)
    if len(cases) == 1:
        axes = [axes]
    for ax, geometry in zip(axes, cases):
        draw_geometry(ax, geometry)
        ax.set_title(geometry.name.replace("_", " "))
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"saved: {path}")


def draw_geometry(ax, geometry: TwoArcSectorGeometry) -> None:
    s_values = np.linspace(0.0, 1.0, 120)
    r_values = np.linspace(0.0, 1.0, 5)
    for r in r_values:
        pts = np.array([physical_point(geometry, float(r), float(s)) for s in s_values])
        lw = 1.5 if r in (0.0, 1.0) else 0.7
        ax.plot(pts[:, 0], pts[:, 1], color="#555555", linewidth=lw)
    for s in np.linspace(0.0, 1.0, 5):
        pts = np.array([physical_point(geometry, float(r), float(s)) for r in np.linspace(0.0, 1.0, 60)])
        ax.plot(pts[:, 0], pts[:, 1], color="#8c8c8c", linewidth=0.75)
    nodes = geometry.nodes
    ax.scatter(nodes[:, 0], nodes[:, 1], s=20, color="#1f5ea8", zorder=3)


def draw_straight_limit(rows: list[dict[str, float | str]], path: Path) -> None:
    limit_rows = [row for row in rows if str(row["case"]).startswith("straight_limit")]
    inv_r = np.array([1.0 / float(row["inner_radius"]) for row in limit_rows])
    sagitta = np.array([float(row["chord_sagitta"]) for row in limit_rows])
    cond = np.array([float(row["basis_condition"]) for row in limit_rows])

    fig, ax1 = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    ax1.loglog(inv_r, sagitta, "o-", color="#c8501b", label="normalized sagitta")
    ax1.set_xlabel(r"$1/R$")
    ax1.set_ylabel("straight-edge deviation")
    ax1.grid(True, which="both", linewidth=0.4, alpha=0.45)
    ax2 = ax1.twinx()
    ax2.loglog(inv_r, cond, "s--", color="#1f5ea8", label="basis condition")
    ax2.set_ylabel("angular basis condition number")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"saved: {path}")


def print_summary(rows: list[dict[str, float | str]]) -> None:
    print("\nAS6 generalized geometry-limit diagnostics")
    print(
        f"{'case':<24} {'phi(deg)':>9} {'minJ/maxJ':>11} {'bnd.err':>11} "
        f"{'sagitta':>11} {'cond':>11} {'Erot':>11} {'epatch':>11}"
    )
    for row in rows:
        print(
            f"{row['case']:<24} {float(row['angle_deg']):9.4g} "
            f"{float(row['detJ_ratio']):11.3e} {float(row['boundary_error']):11.3e} "
            f"{float(row['chord_sagitta']):11.3e} {float(row['basis_condition']):11.3e} "
            f"{float(row['rigid_rotation_energy']):11.3e} {float(row['patch_strain_error']):11.3e}"
        )


if __name__ == "__main__":
    main()
