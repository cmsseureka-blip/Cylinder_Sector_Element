from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import (  # noqa: E402
    Mesh,
    PlaneStressMaterial,
    annular_sector_trig_mesh,
    assemble_stiffness,
    q4_annular_sector_mesh,
    solve_dirichlet,
)

OUT = ROOT / "output" / "sufe_literature_examples"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cook_rows = run_cook_skew_beam()
    curved_rows = run_thick_curved_beam()
    write_csv(cook_rows, OUT / "cook_skew_q4.csv")
    write_csv(curved_rows, OUT / "thick_curved_beam_q4_trig6.csv")
    write_cook_table(cook_rows, OUT / "cook_skew_q4_table.tex")
    write_curved_table(curved_rows, OUT / "thick_curved_beam_q4_trig6_table.tex")
    plot_cook(cook_rows)
    plot_curved(curved_rows)
    draw_literature_meshes()
    print("Cook skew beam")
    for row in cook_rows:
        print(row)
    print("Thick curved beam")
    for row in curved_rows:
        print(row)


def q4_mapped_quad_mesh(corners: list[tuple[float, float]], nx: int, ny: int) -> Mesh:
    bl, br, tr, tl = [np.asarray(c, dtype=float) for c in corners]
    nodes: list[tuple[float, float]] = []
    node_ids = np.empty((ny + 1, nx + 1), dtype=int)
    for j in range(ny + 1):
        eta = j / ny
        left = (1.0 - eta) * bl + eta * tl
        right = (1.0 - eta) * br + eta * tr
        for i in range(nx + 1):
            xi = i / nx
            point = (1.0 - xi) * left + xi * right
            node_ids[j, i] = len(nodes)
            nodes.append((float(point[0]), float(point[1])))
    elements = []
    for j in range(ny):
        for i in range(nx):
            elements.append(
                (
                    int(node_ids[j, i]),
                    int(node_ids[j, i + 1]),
                    int(node_ids[j + 1, i + 1]),
                    int(node_ids[j + 1, i]),
                )
            )
    return Mesh(
        nodes=np.asarray(nodes, dtype=float),
        elements=np.asarray(elements, dtype=int),
        element_type="Q4",
        node_sets={
            "left": node_ids[:, 0].copy(),
            "right": node_ids[:, -1].copy(),
            "top_right": np.array([node_ids[-1, -1]], dtype=int),
        },
    )


def run_cook_skew_beam() -> list[dict[str, float | int | str]]:
    material = PlaneStressMaterial(young_modulus=1.0, poisson_ratio=1.0 / 3.0)
    reference = 23.965
    literature_q4 = {1: 5.97, 2: 11.85, 4: 18.30, 8: 22.08, 16: 23.43}
    rows = []
    for n in [1, 2, 4, 8, 16]:
        mesh = q4_mapped_quad_mesh(
            [(0.0, 0.0), (48.0, 44.0), (48.0, 60.0), (0.0, 44.0)],
            n,
            n,
        )
        K = assemble_stiffness(mesh, material.D, thickness=1.0)
        loads = np.zeros(2 * len(mesh.nodes), dtype=float)
        right = mesh.node_sets["right"]
        traction = 1.0 / 16.0
        for a, b in zip(right[:-1], right[1:]):
            length = float(np.linalg.norm(mesh.nodes[int(b)] - mesh.nodes[int(a)]))
            loads[2 * int(a) + 1] += traction * length / 2.0
            loads[2 * int(b) + 1] += traction * length / 2.0
        prescribed = {}
        for node in mesh.node_sets["left"]:
            prescribed[2 * int(node)] = 0.0
            prescribed[2 * int(node) + 1] = 0.0
        result = solve_dirichlet(K, loads, prescribed)
        tip = int(mesh.node_sets["top_right"][0])
        v_a = float(result.displacement[2 * tip + 1])
        rows.append(
            {
                "case": "cook_skew_beam",
                "element": "Q4",
                "N": n,
                "elements": len(mesh.elements),
                "dof": 2 * len(mesh.nodes),
                "v_A": v_a,
                "normalized_v_A": v_a / reference,
                "literature_Q4_v_A": literature_q4[n],
                "literature_Q4_normalized": literature_q4[n] / reference,
            }
        )
    return rows


def solve_curved_beam(factory, element_name: str, n_theta: int) -> dict[str, float | int | str]:
    material = PlaneStressMaterial(young_modulus=1000.0, poisson_ratio=0.0)
    mesh = factory(
        inner_radius=10.0,
        outer_radius=15.0,
        radial_divisions=1,
        angular_divisions=n_theta,
        theta_start=0.0,
        theta_end=0.5 * np.pi,
    )
    K = assemble_stiffness(mesh, material.D, thickness=1.0)
    loads = np.zeros(2 * len(mesh.nodes), dtype=float)
    inner = mesh.node_sets["inner"]
    a_node = int(inner[np.argmax(mesh.nodes[inner, 1])])
    loads[2 * a_node + 1] = 600.0
    prescribed = {}
    for node in mesh.node_sets["theta_start"]:
        prescribed[2 * int(node)] = 0.0
        prescribed[2 * int(node) + 1] = 0.0
    result = solve_dirichlet(K, loads, prescribed)
    reference = 90.1
    v_a = float(result.displacement[2 * a_node + 1])
    return {
        "case": "thick_curved_beam",
        "element": element_name,
        "N_theta": n_theta,
        "elements": len(mesh.elements),
        "dof": 2 * len(mesh.nodes),
        "v_A": v_a,
        "normalized_v_A": v_a / reference,
    }


def run_thick_curved_beam() -> list[dict[str, float | int | str]]:
    rows = []
    for n in [1, 2, 4, 5, 8]:
        rows.append(solve_curved_beam(q4_annular_sector_mesh, "Q4", n))
        rows.append(solve_curved_beam(annular_sector_trig_mesh, "trig6", n))
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_cook_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{r r r r r}",
        r"\hline",
        r"$N$ & DOF & $v_A$ (Q4) & norm. $v_A$ & lit. norm. Q4 \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{int(row['N'])} & {int(row['dof'])} & "
            f"{float(row['v_A']):.3f} & {float(row['normalized_v_A']):.3f} & "
            f"{float(row['literature_Q4_normalized']):.3f} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_curved_table(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{tabular}{l r r r r}",
        r"\hline",
        r"Element & $N_\theta$ & DOF & $v_A$ & norm. $v_A$ \\",
        r"\hline",
    ]
    for row in rows:
        if int(row["N_theta"]) not in (1, 2, 4, 8):
            continue
        lines.append(
            f"{row['element']} & {int(row['N_theta'])} & {int(row['dof'])} & "
            f"{float(row['v_A']):.3f} & {float(row['normalized_v_A']):.3f} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_cook(rows: list[dict]) -> None:
    n = np.array([int(row["N"]) for row in rows], dtype=float)
    ours = np.array([float(row["normalized_v_A"]) for row in rows])
    lit = np.array([float(row["literature_Q4_normalized"]) for row in rows])
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.plot(n, ours, "o-", label="Q4 reproduced")
    ax.plot(n, lit, "s--", label="Q4 in Jung et al.")
    ax.axhline(1.0, color="#888888", linewidth=0.9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(n, [str(int(v)) for v in n])
    ax.set_xlabel(r"mesh layers $N$")
    ax.set_ylabel(r"normalized $v_A$")
    ax.set_title("Cook skew beam")
    ax.legend()
    fig.savefig(OUT / "cook_skew_q4_reproduction.pdf", bbox_inches="tight")
    fig.savefig(OUT / "cook_skew_q4_reproduction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_curved(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for element, marker in [("Q4", "o"), ("trig6", "s")]:
        subset = [row for row in rows if row["element"] == element]
        n = np.array([int(row["N_theta"]) for row in subset], dtype=float)
        vals = np.array([float(row["normalized_v_A"]) for row in subset])
        ax.plot(n, vals, marker + "-", label=element)
    ax.axhline(1.0, color="#888888", linewidth=0.9, label="reference")
    ax.axhline(0.643, color="#888888", linestyle=":", linewidth=0.9, label="Q4 lit. at coarse mesh")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_xlabel(r"angular divisions $N_\theta$")
    ax.set_ylabel(r"normalized $v_A$")
    ax.set_title("Thick curved beam")
    ax.legend()
    fig.savefig(OUT / "thick_curved_beam_q4_trig6.pdf", bbox_inches="tight")
    fig.savefig(OUT / "thick_curved_beam_q4_trig6.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_literature_meshes() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    draw_cook_mesh(axes[0], 4)
    draw_curved_mesh(axes[1], 4)
    fig.savefig(OUT / "literature_benchmark_meshes.pdf", bbox_inches="tight")
    fig.savefig(OUT / "literature_benchmark_meshes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_cook_mesh(ax, n: int) -> None:
    mesh = q4_mapped_quad_mesh([(0, 0), (48, 44), (48, 60), (0, 44)], n, n)
    for conn in mesh.elements:
        poly = mesh.nodes[list(conn) + [conn[0]]]
        ax.plot(poly[:, 0], poly[:, 1], color="#222222", linewidth=0.7)
    ax.scatter(mesh.nodes[:, 0], mesh.nodes[:, 1], s=6, color="#222222")
    ax.arrow(50, 52, 0, 5, head_width=1.0, head_length=1.8, color="#d62728", linewidth=1.0)
    ax.text(50.5, 57.5, "P", color="#d62728", fontsize=9)
    ax.text(24, -7, "Cook skew beam", ha="center", fontsize=9)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_curved_mesh(ax, n: int) -> None:
    mesh = annular_sector_trig_mesh(10, 15, radial_divisions=1, angular_divisions=n, theta_start=0, theta_end=0.5 * np.pi)
    for conn in mesh.elements:
        coords = mesh.nodes[conn]
        ax.plot(coords[[0, 2, 4], 0], coords[[0, 2, 4], 1], color="#1f77b4", linewidth=1.0)
        ax.plot(coords[[1, 3, 5], 0], coords[[1, 3, 5], 1], color="#1f77b4", linewidth=1.0)
        ax.plot(coords[[0, 1], 0], coords[[0, 1], 1], color="#222222", linewidth=0.7)
        ax.plot(coords[[4, 5], 0], coords[[4, 5], 1], color="#222222", linewidth=0.7)
    ax.scatter(mesh.nodes[:, 0], mesh.nodes[:, 1], s=8, color="#222222")
    ax.arrow(-1.1, 10.0, 0, 2.2, head_width=0.5, head_length=0.8, color="#d62728", linewidth=1.0)
    ax.text(-2.0, 12.7, "P", color="#d62728", fontsize=9)
    ax.text(7.5, -2.0, "thick curved beam", ha="center", fontsize=9)
    ax.set_aspect("equal")
    ax.axis("off")


if __name__ == "__main__":
    main()
