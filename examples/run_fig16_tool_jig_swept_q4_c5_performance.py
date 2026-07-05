from __future__ import annotations

import csv
import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from examples.draw_fig16_tool_jig_swept_q4_only import build_paper_style_swept_mesh  # noqa: E402
from examples.run_fig16_tool_jig_comparison import (  # noqa: E402
    MixedMesh,
    assemble,
    boundary_edges,
    sample_von_mises,
)
from plate_element.elements import q4_shape_derivatives, q4_strain  # noqa: E402
from plate_element.material import PlaneStressMaterial  # noqa: E402
from plate_element.post import von_mises_plane_stress  # noqa: E402
from plate_element.solver import element_dofs, solve_dirichlet  # noqa: E402
from plate_element.transition import (  # noqa: E402
    transition5_shape_functions,
    transition5_shape_gradients,
    transition5_strain,
)

OUT = ROOT / "output" / "fig16_tool_jig"


def q4_shape_functions(xi: float, eta: float) -> np.ndarray:
    """Return bilinear Q4 shape functions in the local [-1, 1]^2 domain."""

    x = float(xi)
    e = float(eta)
    return 0.25 * np.array(
        [
            (1.0 - x) * (1.0 - e),
            (1.0 + x) * (1.0 - e),
            (1.0 + x) * (1.0 + e),
            (1.0 - x) * (1.0 + e),
        ],
        dtype=float,
    )


def inverse_q4(coords: np.ndarray, point: np.ndarray) -> tuple[float, float, float] | None:
    """Return local coordinates and residual if a point lies in a Q4 element."""

    xi_eta = np.zeros(2, dtype=float)
    for _ in range(20):
        N = q4_shape_functions(float(xi_eta[0]), float(xi_eta[1]))
        xy = N @ coords
        residual = point - xy
        if float(np.linalg.norm(residual)) <= 1.0e-11:
            break
        J = q4_shape_derivatives(float(xi_eta[0]), float(xi_eta[1])) @ coords
        try:
            xi_eta += np.linalg.solve(J, residual)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(xi_eta)) or np.max(np.abs(xi_eta)) > 4.0:
            return None
    N = q4_shape_functions(float(xi_eta[0]), float(xi_eta[1]))
    distance = float(np.linalg.norm(N @ coords - point))
    if np.all(xi_eta >= -1.0 - 1.0e-8) and np.all(xi_eta <= 1.0 + 1.0e-8):
        return float(xi_eta[0]), float(xi_eta[1]), distance
    return None


def inverse_t5(coords: np.ndarray, point: np.ndarray, angle: float) -> tuple[float, float, float] | None:
    """Return local coordinates and residual if a point lies in a T5/C5 element."""

    best: tuple[float, float, float] | None = None
    for start in ((0.2, 0.25), (0.2, 0.5), (0.2, 0.75), (0.6, 0.5), (0.9, 0.5)):
        xi_s = np.array(start, dtype=float)
        failed = False
        for _ in range(25):
            N = transition5_shape_functions(float(xi_s[0]), float(xi_s[1]), angle)
            xy = N @ coords
            residual = point - xy
            if float(np.linalg.norm(residual)) <= 1.0e-11:
                break
            dN = transition5_shape_gradients(float(xi_s[0]), float(xi_s[1]), angle)
            J = coords.T @ dN.T
            try:
                xi_s += np.linalg.solve(J, residual)
            except np.linalg.LinAlgError:
                failed = True
                break
            if not np.all(np.isfinite(xi_s)) or np.max(np.abs(xi_s)) > 4.0:
                failed = True
                break
        if failed:
            continue
        N = transition5_shape_functions(float(xi_s[0]), float(xi_s[1]), angle)
        distance = float(np.linalg.norm(N @ coords - point))
        if np.all(xi_s >= -1.0e-8) and np.all(xi_s <= 1.0 + 1.0e-8):
            candidate = (float(xi_s[0]), float(xi_s[1]), distance)
            if best is None or candidate[2] < best[2]:
                best = candidate
    return best


def point_p_location(mesh: MixedMesh, boundary_offset: float = 1.0e-3) -> np.ndarray:
    """Return a point near the upper-left slot corner used for local stress comparison."""

    left_center = np.array(
        mesh.metadata.get("left_center", (0.05, 0.5 * float(mesh.metadata["height"]))),
        dtype=float,
    )
    radius = float(mesh.metadata["radius"])
    theta = 0.75 * np.pi
    return left_center + (radius + boundary_offset) * np.array([np.cos(theta), np.sin(theta)])


def sample_stress_near_point(
    mesh: MixedMesh,
    displacement: np.ndarray,
    material: PlaneStressMaterial,
    point: np.ndarray,
) -> dict[str, float]:
    """Sample stress at the integration-like point nearest to a target physical point."""

    best_distance = np.inf
    best_xy: np.ndarray | None = None
    best_stress: np.ndarray | None = None
    exact_xy: np.ndarray | None = None
    exact_stress: np.ndarray | None = None
    exact_distance = np.inf
    q4_points = np.linspace(-0.8, 0.8, 5)
    t5_xi_points = np.array([0.04, 0.12, 0.25, 0.5, 0.75], dtype=float)
    t5_s_points = np.array([0.08, 0.25, 0.5, 0.75, 0.92], dtype=float)

    for element in mesh.elements:
        conn = np.array(element.conn, dtype=int)
        coords = mesh.nodes[conn]
        element_u = displacement[element_dofs(conn)]
        margin = 0.25 * max(np.ptp(coords[:, 0]), np.ptp(coords[:, 1]), 1.0e-12)
        near_bbox = (
            np.min(coords[:, 0]) - margin <= point[0] <= np.max(coords[:, 0]) + margin
            and np.min(coords[:, 1]) - margin <= point[1] <= np.max(coords[:, 1]) + margin
        )
        if element.kind == "Q4":
            if near_bbox:
                inverse = inverse_q4(coords, point)
                if inverse is not None and inverse[2] < exact_distance:
                    xi, eta, distance = inverse
                    N = q4_shape_functions(xi, eta)
                    strain = q4_strain(coords, element_u, xi, eta)
                    exact_xy = N @ coords
                    exact_stress = material.D @ strain
                    exact_distance = distance
            for xi in q4_points:
                for eta in q4_points:
                    N = q4_shape_functions(float(xi), float(eta))
                    xy = N @ coords
                    distance = float(np.linalg.norm(xy - point))
                    if distance < best_distance:
                        strain = q4_strain(coords, element_u, float(xi), float(eta))
                        best_distance = distance
                        best_xy = xy
                        best_stress = material.D @ strain
        elif element.kind == "T5":
            if element.angle is None:
                raise ValueError("T5 element requires an angle")
            if near_bbox:
                inverse = inverse_t5(coords, point, float(element.angle))
                if inverse is not None and inverse[2] < exact_distance:
                    xi, s, distance = inverse
                    N = transition5_shape_functions(xi, s, float(element.angle))
                    strain = transition5_strain(coords, element_u, float(element.angle), xi, s)
                    exact_xy = N @ coords
                    exact_stress = material.D @ strain
                    exact_distance = distance
            for xi in t5_xi_points:
                for s in t5_s_points:
                    N = transition5_shape_functions(float(xi), float(s), float(element.angle))
                    xy = N @ coords
                    distance = float(np.linalg.norm(xy - point))
                    if distance < best_distance:
                        strain = transition5_strain(coords, element_u, float(element.angle), float(xi), float(s))
                        best_distance = distance
                        best_xy = xy
                        best_stress = material.D @ strain
        else:
            raise ValueError(f"unsupported element kind {element.kind}")

    if best_xy is None or best_stress is None:
        raise RuntimeError("failed to sample point stress")
    if exact_xy is not None and exact_stress is not None and exact_distance <= 1.0e-7:
        best_xy = exact_xy
        best_stress = exact_stress
        best_distance = exact_distance
    return {
        "point_P_x": float(point[0]),
        "point_P_y": float(point[1]),
        "point_P_sample_x": float(best_xy[0]),
        "point_P_sample_y": float(best_xy[1]),
        "point_P_sample_distance": best_distance,
        "sigma_x_P": float(best_stress[0]),
        "sigma_y_P": float(best_stress[1]),
        "tau_xy_P": float(best_stress[2]),
        "von_mises_P": float(von_mises_plane_stress(best_stress.reshape(1, 3))[0]),
    }


def top_pressure_loads(mesh: MixedMesh, pressure: float, thickness: float) -> np.ndarray:
    height = float(mesh.metadata["height"])
    loads = np.zeros(2 * len(mesh.nodes), dtype=float)
    for n0, n1 in boundary_edges(mesh):
        p0 = mesh.nodes[n0]
        p1 = mesh.nodes[n1]
        if np.isclose(p0[1], height) and np.isclose(p1[1], height):
            length = float(np.linalg.norm(p1 - p0))
            loads[2 * n0 + 1] -= 0.5 * pressure * thickness * length
            loads[2 * n1 + 1] -= 0.5 * pressure * thickness * length
    return loads


def solve_case(
    *,
    mesh_name: str,
    mesh: MixedMesh,
    material: PlaneStressMaterial,
    pressure: float,
    thickness: float,
) -> dict[str, float | int | str]:
    t0 = time.perf_counter()
    K = assemble(mesh, material.D, thickness)
    t_assemble = time.perf_counter() - t0

    loads = top_pressure_loads(mesh, pressure, thickness)
    prescribed: dict[int, float] = {}
    for node, xy in enumerate(mesh.nodes):
        if np.isclose(xy[0], 0.0):
            prescribed[2 * node] = 0.0
            prescribed[2 * node + 1] = 0.0

    t1 = time.perf_counter()
    result = solve_dirichlet(K, loads, prescribed)
    t_solve = time.perf_counter() - t1

    displacement = result.displacement
    vm = sample_von_mises(mesh, displacement, material)
    point_stress = sample_stress_near_point(mesh, displacement, material, point_p_location(mesh))
    point_b = np.array([float(mesh.metadata["length"]), float(mesh.metadata["height"])])
    b_id = int(np.argmin(np.linalg.norm(mesh.nodes - point_b, axis=1)))
    energy = 0.5 * float(displacement @ (K @ displacement))
    top_load = float(np.sum(loads[1::2]))
    reaction_y = float(np.sum(result.reactions[1::2]))

    return {
        "mesh": mesh_name,
        "N": int(mesh.metadata["N"]),
        "nodes": len(mesh.nodes),
        "dofs": 2 * len(mesh.nodes),
        "elements": len(mesh.elements),
        "q4_elements": sum(1 for element in mesh.elements if element.kind == "Q4"),
        "c5_elements": sum(1 for element in mesh.elements if element.kind == "T5"),
        "u_B": float(displacement[2 * b_id]),
        "v_B": float(displacement[2 * b_id + 1]),
        "strain_energy": energy,
        "max_von_mises": float(np.max(vm)),
        "mean_von_mises": float(np.mean(vm)),
        **point_stress,
        "top_load_y": top_load,
        "reaction_y": reaction_y,
        "reaction_balance_y": reaction_y + top_load,
        "assemble_s": t_assemble,
        "solve_s": t_solve,
        "total_s": t_assemble + t_solve,
    }


def add_reference_errors(rows: list[dict[str, float | int | str]], reference: dict[str, float | int | str]) -> None:
    ref_energy = abs(float(reference["strain_energy"]))
    ref_vb = abs(float(reference["v_B"]))
    ref_vm = abs(float(reference["max_von_mises"]))
    ref_sigma_y_p = abs(float(reference["sigma_y_P"]))
    ref_tau_xy_p = max(abs(float(reference["tau_xy_P"])), 1.0e-30)
    ref_vm_p = abs(float(reference["von_mises_P"]))
    for row in rows:
        row["energy_error_pct"] = 100.0 * abs(float(row["strain_energy"]) - float(reference["strain_energy"])) / ref_energy
        row["v_B_error_pct"] = 100.0 * abs(abs(float(row["v_B"])) - ref_vb) / ref_vb
        row["max_vm_error_pct"] = 100.0 * abs(float(row["max_von_mises"]) - float(reference["max_von_mises"])) / ref_vm
        row["sigma_y_P_error_pct"] = 100.0 * abs(float(row["sigma_y_P"]) - float(reference["sigma_y_P"])) / ref_sigma_y_p
        row["tau_xy_P_error_pct"] = 100.0 * abs(float(row["tau_xy_P"]) - float(reference["tau_xy_P"])) / ref_tau_xy_p
        row["von_mises_P_error_pct"] = 100.0 * abs(float(row["von_mises_P"]) - float(reference["von_mises_P"])) / ref_vm_p


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict[str, float | int | str]], path: Path) -> None:
    selected = [row for row in rows if int(row["N"]) in {1, 2, 4, 8}]
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\hline",
        r"Mesh & $N$ & DOF & C5 & $v_B$ & Energy & $e_U$ (\%) & $e_v$ (\%) \\",
        r"\hline",
    ]
    for row in selected:
        lines.append(
            f"{row['mesh']} & {int(row['N'])} & {int(row['dofs'])} & {int(row['c5_elements'])} & "
            f"{float(row['v_B']):.3e} & {float(row['strain_energy']):.3e} & "
            f"{float(row['energy_error_pct']):.2f} & {float(row['v_B_error_pct']):.2f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_errors(rows: list[dict[str, float | int | str]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.1), constrained_layout=True)
    styles = {
        "swept Q4": {"marker": "o", "color": "#555555"},
        "Q4 + C5": {"marker": "s", "color": "#2b6cb0"},
    }
    for mesh_name, style in styles.items():
        subset = [row for row in rows if row["mesh"] == mesh_name and int(row["N"]) in {1, 2, 4, 8}]
        subset.sort(key=lambda row: int(row["N"]))
        x = np.array([int(row["dofs"]) for row in subset], dtype=float)
        axes[0].loglog(x, [float(row["energy_error_pct"]) for row in subset], label=mesh_name, **style)
        axes[1].loglog(x, [float(row["v_B_error_pct"]) for row in subset], label=mesh_name, **style)
    axes[0].set_ylabel("strain-energy error (%)")
    axes[1].set_ylabel(r"$|v_B|$ error (%)")
    for ax in axes:
        ax.set_xlabel("DOF")
        ax.grid(True, which="both", color="#dddddd", lw=0.6)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_point_p_stress(rows: list[dict[str, float | int | str]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), constrained_layout=True)
    styles = {
        "swept Q4": {"marker": "o", "color": "#555555"},
        "Q4 + C5": {"marker": "s", "color": "#2b6cb0"},
    }
    reference_rows = [row for row in rows if "reference" in str(row["mesh"])]
    reference = reference_rows[0] if reference_rows else None
    for mesh_name, style in styles.items():
        subset = [row for row in rows if row["mesh"] == mesh_name]
        subset.sort(key=lambda row: int(row["N"]))
        x = np.array([int(row["dofs"]) for row in subset], dtype=float)
        axes[0].semilogx(x, [abs(float(row["sigma_y_P"])) for row in subset], label=mesh_name, **style)
        axes[1].loglog(x, [float(row["sigma_y_P_error_pct"]) for row in subset], label=mesh_name, **style)
    if reference is not None:
        axes[0].axhline(abs(float(reference["sigma_y_P"])), color="#222222", lw=0.9, ls="--", label="Q4 reference")
    axes[0].set_ylabel(r"$|\sigma_y(P)|$")
    axes[1].set_ylabel(r"$\sigma_y(P)$ error (%)")
    for ax in axes:
        ax.set_xlabel("DOF")
        ax.grid(True, which="both", color="#dddddd", lw=0.6)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_coarse_bars(rows: list[dict[str, float | int | str]], path: Path, reference_label: str) -> None:
    coarse = [row for row in rows if int(row["N"]) in {1, 2}]
    labels = [f"{row['mesh']}\nN={int(row['N'])}" for row in coarse]
    energy = [float(row["energy_error_pct"]) for row in coarse]
    disp = [float(row["v_B_error_pct"]) for row in coarse]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.4, 3.1), constrained_layout=True)
    ax.bar(x - width / 2, energy, width, label="energy")
    ax.bar(x + width / 2, disp, width, label=r"$|v_B|$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(f"error to {reference_label} (%)")
    ax.grid(True, axis="y", color="#dddddd", lw=0.6)
    ax.legend(frameon=False)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-n", type=int, default=64, help="Q4 reference radial sweep count.")
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Mesh levels to compare.",
    )
    return parser.parse_args()


def estimate_mesh_size(n_radial: int) -> tuple[int, int, int]:
    elements = 16 * n_radial * n_radial
    nodes = (n_radial + 1) * 16 * n_radial
    dofs = 2 * nodes
    return elements, nodes, dofs


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.3)
    pressure = 10.0
    thickness = 0.01
    rows: list[dict[str, float | int | str]] = []

    for n_radial in args.levels:
        for mesh_name, use_c5 in (("swept Q4", False), ("Q4 + C5", True)):
            mesh = build_paper_style_swept_mesh(n_radial=n_radial, use_c5=use_c5)
            row = solve_case(mesh_name=mesh_name, mesh=mesh, material=material, pressure=pressure, thickness=thickness)
            rows.append(row)
            print({key: value for key, value in row.items() if key not in {"top_load_y", "reaction_y"}})

    ref_elements, ref_nodes, ref_dofs = estimate_mesh_size(args.reference_n)
    print(
        {
            "reference": f"swept Q4 N={args.reference_n}",
            "estimated_elements": ref_elements,
            "estimated_nodes": ref_nodes,
            "estimated_dofs": ref_dofs,
        }
    )
    reference_mesh = build_paper_style_swept_mesh(n_radial=args.reference_n, use_c5=False)
    reference = solve_case(
        mesh_name=f"swept Q4 reference N={args.reference_n}",
        mesh=reference_mesh,
        material=material,
        pressure=pressure,
        thickness=thickness,
    )
    rows.append(reference)
    add_reference_errors(rows, reference)

    stem = OUT / f"fig16_tool_jig_swept_q4_c5_q4refN{args.reference_n}"
    write_csv(rows, stem.with_suffix(".csv"))
    write_latex(rows, OUT / f"{stem.name}_table.tex")
    plot_errors(rows, OUT / f"{stem.name}_errors")
    plot_point_p_stress(rows, OUT / f"{stem.name}_pointP_stress")
    plot_coarse_bars(rows, OUT / f"{stem.name}_coarse_error_bars", f"Q4 N={args.reference_n} reference")


if __name__ == "__main__":
    main()
