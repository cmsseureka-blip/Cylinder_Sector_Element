from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element.elements import q4_stiffness, q4_strain  # noqa: E402
from plate_element.material import PlaneStressMaterial  # noqa: E402
from plate_element.post import von_mises_plane_stress  # noqa: E402
from plate_element.solver import element_dofs, solve_dirichlet  # noqa: E402
from plate_element.transition import transition6_stiffness, transition6_strain  # noqa: E402

OUT = ROOT / "output" / "tool_jig_hybrid"


@dataclass(frozen=True)
class MixedElement:
    kind: str
    conn: tuple[int, ...]
    angle: float | None = None


@dataclass(frozen=True)
class MixedMesh:
    nodes: np.ndarray
    elements: tuple[MixedElement, ...]
    node_sets: dict[str, np.ndarray]
    metadata: dict[str, float | tuple[float, float]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=210.0e9, poisson_ratio=0.30)
    all_q4 = build_tool_jig_mesh("all_q4")
    hybrid = build_tool_jig_mesh("hybrid")
    q4_result = solve_case(all_q4, material)
    hybrid_result = solve_case(hybrid, material)
    rows = [q4_result, hybrid_result]

    write_csv(rows, OUT / "tool_jig_q4_vs_hybrid_results.csv")
    write_latex(rows, OUT / "tool_jig_q4_vs_hybrid_results_table.tex")
    draw_mesh_comparison(all_q4, hybrid, OUT / "tool_jig_q4_vs_hybrid_mesh")
    draw_stress_comparison(
        all_q4,
        q4_result["displacement"],
        hybrid,
        hybrid_result["displacement"],
        material,
        OUT / "tool_jig_q4_vs_hybrid_stress",
    )
    for row in rows:
        printable = {k: v for k, v in row.items() if k != "displacement"}
        print(printable)


def build_tool_jig_mesh(mode: str) -> MixedMesh:
    if mode not in {"all_q4", "hybrid"}:
        raise ValueError("mode must be all_q4 or hybrid")

    length = 7.0
    height = 4.0
    center = np.array([1.75, 2.0], dtype=float)
    hole_radius = 0.55
    box_half = 1.0

    nodes: list[tuple[float, float]] = []
    node_map: dict[tuple[float, float], int] = {}
    elements: list[MixedElement] = []

    def add_node(point: tuple[float, float] | np.ndarray) -> int:
        x, y = np.asarray(point, dtype=float)
        key = (round(float(x), 10), round(float(y), 10))
        if key not in node_map:
            node_map[key] = len(nodes)
            nodes.append((float(x), float(y)))
        return node_map[key]

    x_lines = np.array([0.0, 0.75, 1.75, 2.75, 3.75, 4.75, 5.75, length], dtype=float)
    y_lines = np.array([0.0, 1.0, 2.0, 3.0, height], dtype=float)

    ids = np.empty((len(y_lines), len(x_lines)), dtype=int)
    for iy, y in enumerate(y_lines):
        for ix, x in enumerate(x_lines):
            ids[iy, ix] = add_node((x, y))

    x_min = center[0] - box_half
    x_max = center[0] + box_half
    y_min = center[1] - box_half
    y_max = center[1] + box_half

    for iy in range(len(y_lines) - 1):
        for ix in range(len(x_lines) - 1):
            x0, x1 = x_lines[ix], x_lines[ix + 1]
            y0, y1 = y_lines[iy], y_lines[iy + 1]
            inside_transition_box = (
                x0 >= x_min - 1.0e-12
                and x1 <= x_max + 1.0e-12
                and y0 >= y_min - 1.0e-12
                and y1 <= y_max + 1.0e-12
            )
            if inside_transition_box:
                continue
            conn = (
                int(ids[iy, ix]),
                int(ids[iy, ix + 1]),
                int(ids[iy + 1, ix + 1]),
                int(ids[iy + 1, ix]),
            )
            elements.append(MixedElement("Q4", conn))

    inner_nodes = []
    for angle in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        p = center + hole_radius * np.array([np.cos(angle), np.sin(angle)])
        inner_nodes.append(add_node(p))

    outer_by_quadrant = [
        [
            add_node((center[0] + box_half, center[1])),
            add_node((center[0] + box_half, center[1] + box_half)),
            add_node((center[0], center[1] + box_half)),
        ],
        [
            add_node((center[0], center[1] + box_half)),
            add_node((center[0] - box_half, center[1] + box_half)),
            add_node((center[0] - box_half, center[1])),
        ],
        [
            add_node((center[0] - box_half, center[1])),
            add_node((center[0] - box_half, center[1] - box_half)),
            add_node((center[0], center[1] - box_half)),
        ],
        [
            add_node((center[0], center[1] - box_half)),
            add_node((center[0] + box_half, center[1] - box_half)),
            add_node((center[0] + box_half, center[1])),
        ],
    ]

    for q in range(4):
        i0 = (2 * q) % 8
        i1 = (2 * q + 1) % 8
        i2 = (2 * q + 2) % 8
        n0, n1, n2 = inner_nodes[i0], inner_nodes[i1], inner_nodes[i2]
        m0, m1, m2 = outer_by_quadrant[q]
        if mode == "hybrid":
            elements.append(MixedElement("T6", (n0, n1, n2, m0, m1, m2), 0.5 * np.pi))
        else:
            elements.append(MixedElement("Q4", (n0, m0, m1, n1)))
            elements.append(MixedElement("Q4", (n1, m1, m2, n2)))

    used_nodes = sorted({node for element in elements for node in element.conn})
    remap = {old: new for new, old in enumerate(used_nodes)}
    compact_nodes = [nodes[old] for old in used_nodes]
    compact_elements = [
        MixedElement(element.kind, tuple(remap[node] for node in element.conn), element.angle)
        for element in elements
    ]

    node_array = np.asarray(compact_nodes, dtype=float)
    left = np.where(np.isclose(node_array[:, 0], 0.0))[0]
    right = np.where(np.isclose(node_array[:, 0], length))[0]
    pin = left[np.argmin(np.abs(node_array[left, 1] - center[1]))]
    return MixedMesh(
        nodes=node_array,
        elements=tuple(compact_elements),
        node_sets={
            "left": left.astype(int),
            "right": right.astype(int),
            "pin_y": np.array([int(pin)], dtype=int),
            "hole": np.asarray([remap[node] for node in inner_nodes], dtype=int),
        },
        metadata={
            "mode": mode,
            "length": length,
            "height": height,
            "center": (float(center[0]), float(center[1])),
            "hole_radius": hole_radius,
            "box_half": box_half,
        },
    )


def solve_case(mesh: MixedMesh, material: PlaneStressMaterial) -> dict[str, float | str | np.ndarray]:
    thickness = 1.0
    imposed_ux = 1.0e-3
    K = assemble_mixed_stiffness(mesh, material.D, thickness)
    loads = np.zeros(2 * len(mesh.nodes), dtype=float)
    prescribed: dict[int, float] = {}
    for node in mesh.node_sets["left"]:
        prescribed[2 * int(node)] = 0.0
    for node in mesh.node_sets["right"]:
        prescribed[2 * int(node)] = imposed_ux
    prescribed[2 * int(mesh.node_sets["pin_y"][0]) + 1] = 0.0

    result = solve_dirichlet(K, loads, prescribed)
    vm_values = sample_von_mises(mesh, result.displacement, material)
    right_reaction = sum(float(result.reactions[2 * int(node)]) for node in mesh.node_sets["right"])
    nominal_stress = material.young_modulus * imposed_ux / float(mesh.metadata["length"])
    polygon_area = 0.5 * 8 * float(mesh.metadata["hole_radius"]) ** 2 * np.sin(2.0 * np.pi / 8)
    circle_area = np.pi * float(mesh.metadata["hole_radius"]) ** 2
    if mesh.metadata["mode"] == "hybrid":
        hole_area_error = 0.0
        boundary_error = 0.0
    else:
        hole_area_error = abs(polygon_area - circle_area) / circle_area
        boundary_error = float(mesh.metadata["hole_radius"]) * (1.0 - np.cos(np.pi / 8))

    return {
        "mesh": str(mesh.metadata["mode"]),
        "nodes": len(mesh.nodes),
        "dofs": 2 * len(mesh.nodes),
        "q4_elements": sum(1 for element in mesh.elements if element.kind == "Q4"),
        "transition_elements": sum(1 for element in mesh.elements if element.kind == "T6"),
        "hole_boundary_error": boundary_error,
        "hole_area_error": hole_area_error,
        "right_reaction": abs(right_reaction),
        "max_vm_over_nominal": float(np.max(vm_values) / nominal_stress),
        "max_hole_vm_over_nominal": max_hole_von_mises(mesh, result.displacement, material) / nominal_stress,
        "displacement": result.displacement,
    }


def assemble_mixed_stiffness(mesh: MixedMesh, D: np.ndarray, thickness: float):
    K = lil_matrix((2 * len(mesh.nodes), 2 * len(mesh.nodes)), dtype=float)
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        if element.kind == "Q4":
            ke = q4_stiffness(coords, D, thickness)
        elif element.kind == "T6":
            if element.angle is None:
                raise ValueError("transition element requires an angle")
            ke = transition6_stiffness(coords, D, element.angle, thickness)
        else:
            raise ValueError(f"unsupported element kind {element.kind}")
        dofs = element_dofs(np.asarray(element.conn, dtype=int), 2)
        for a, ia in enumerate(dofs):
            for b, ib in enumerate(dofs):
                K[ia, ib] += ke[a, b]
    return K.tocsr()


def sample_von_mises(mesh: MixedMesh, displacement: np.ndarray, material: PlaneStressMaterial) -> np.ndarray:
    values = []
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        ue = displacement[element_dofs(np.asarray(element.conn, dtype=int), 2)]
        if element.kind == "Q4":
            for xi in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                for eta in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                    stress = material.D @ q4_strain(coords, ue, xi, eta)
                    values.append(float(von_mises_plane_stress(stress)))
        else:
            assert element.angle is not None
            for xi in (0.25, 0.5, 0.75):
                for s in (0.125, 0.375, 0.625, 0.875):
                    stress = material.D @ transition6_strain(coords, ue, element.angle, xi, s)
                    values.append(float(von_mises_plane_stress(stress)))
    return np.asarray(values, dtype=float)


def max_hole_von_mises(mesh: MixedMesh, displacement: np.ndarray, material: PlaneStressMaterial) -> float:
    center = np.asarray(mesh.metadata["center"], dtype=float)
    box_half = float(mesh.metadata["box_half"])
    values = []
    for element in mesh.elements:
        coords = mesh.nodes[list(element.conn)]
        if np.linalg.norm(np.mean(coords, axis=0) - center) > 1.55 * box_half:
            continue
        ue = displacement[element_dofs(np.asarray(element.conn, dtype=int), 2)]
        if element.kind == "Q4":
            for xi in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                for eta in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
                    values.append(float(von_mises_plane_stress(material.D @ q4_strain(coords, ue, xi, eta))))
        else:
            assert element.angle is not None
            for xi in (0.2, 0.5, 0.8):
                for s in (0.1, 0.3, 0.5, 0.7, 0.9):
                    values.append(
                        float(von_mises_plane_stress(material.D @ transition6_strain(coords, ue, element.angle, xi, s)))
                    )
    return float(max(values))


def element_plot_value(
    mesh: MixedMesh,
    element: MixedElement,
    displacement: np.ndarray,
    material: PlaneStressMaterial,
) -> float:
    coords = mesh.nodes[list(element.conn)]
    ue = displacement[element_dofs(np.asarray(element.conn, dtype=int), 2)]
    if element.kind == "Q4":
        stress = material.D @ q4_strain(coords, ue, 0.0, 0.0)
    else:
        assert element.angle is not None
        stress = material.D @ transition6_strain(coords, ue, element.angle, 0.5, 0.5)
    return float(von_mises_plane_stress(stress))


def element_polygon(mesh: MixedMesh, element: MixedElement) -> np.ndarray:
    coords = mesh.nodes[list(element.conn)]
    if element.kind == "Q4":
        return coords
    inner = coords[:3]
    outer = coords[3:]
    center = np.asarray(mesh.metadata["center"], dtype=float)
    a0 = np.arctan2(inner[0, 1] - center[1], inner[0, 0] - center[0])
    a1 = np.arctan2(inner[2, 1] - center[1], inner[2, 0] - center[0])
    while a1 <= a0:
        a1 += 2.0 * np.pi
    radius = float(mesh.metadata["hole_radius"])
    theta = np.linspace(a0, a1, 24)
    arc = np.column_stack([center[0] + radius * np.cos(theta), center[1] + radius * np.sin(theta)])
    return np.vstack([arc, outer[2], outer[1], outer[0]])


def draw_mesh_comparison(all_q4: MixedMesh, hybrid: MixedMesh, stem: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)
    for ax, mesh, title in zip(axes, [all_q4, hybrid], ["all-Q4 chordal mesh", "Q4 + local trig-transition patch"]):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        for element in mesh.elements:
            poly = element_polygon(mesh, element)
            face = "#d9ecff" if element.kind == "T6" else "#ffffff"
            edge = "#2b6cb0" if element.kind == "T6" else "#5f6368"
            lw = 0.95 if element.kind == "T6" else 0.65
            ax.add_patch(Polygon(poly, closed=True, facecolor=face, edgecolor=edge, linewidth=lw))
        ax.scatter(mesh.nodes[:, 0], mesh.nodes[:, 1], s=8, color="#5f6368", zorder=4)
        ax.set_xlim(-0.15, float(mesh.metadata["length"]) + 0.15)
        ax.set_ylim(-0.15, float(mesh.metadata["height"]) + 0.15)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_stress_comparison(
    all_q4: MixedMesh,
    all_q4_u: np.ndarray,
    hybrid: MixedMesh,
    hybrid_u: np.ndarray,
    material: PlaneStressMaterial,
    stem: Path,
) -> None:
    values = []
    for mesh, u in [(all_q4, all_q4_u), (hybrid, hybrid_u)]:
        for element in mesh.elements:
            values.append(element_plot_value(mesh, element, u, material))
    vmax = np.percentile(values, 96.0)
    vmin = min(values)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)
    for ax, mesh, u, title in zip(
        axes,
        [all_q4, hybrid],
        [all_q4_u, hybrid_u],
        ["all-Q4", "Q4 + local trig-transition"],
    ):
        patches = []
        colors = []
        for element in mesh.elements:
            patches.append(Polygon(element_polygon(mesh, element), closed=True))
            colors.append(element_plot_value(mesh, element, u, material))
        collection = PatchCollection(patches, cmap="viridis", edgecolor="#444444", linewidth=0.35)
        collection.set_array(np.asarray(colors, dtype=float))
        collection.set_clim(vmin, vmax)
        ax.add_collection(collection)
        for element in mesh.elements:
            if element.kind == "T6":
                ax.add_patch(
                    Polygon(element_polygon(mesh, element), closed=True, fill=False, edgecolor="#2b6cb0", linewidth=1.0)
                )
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-0.15, float(mesh.metadata["length"]) + 0.15)
        ax.set_ylim(-0.15, float(mesh.metadata["height"]) + 0.15)
    cbar = fig.colorbar(collection, ax=axes, shrink=0.82)
    cbar.set_label("von Mises stress")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_csv(rows: list[dict[str, float | str | np.ndarray]], path: Path) -> None:
    keys = [key for key in rows[0] if key != "displacement"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in keys})


def write_latex(rows: list[dict[str, float | str | np.ndarray]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\hline",
        r"Mesh & DOF & Q4 elems. & T6 elems. & Hole area err. & Hole bdy. err. & Reaction & Max hole $\sigma_{vm}/\sigma_0$ \\",
        r"\hline",
    ]
    for row in rows:
        name = str(row["mesh"]).replace("_", r"\_")
        lines.append(
            f"{name} & "
            f"{int(row['dofs'])} & "
            f"{int(row['q4_elements'])} & "
            f"{int(row['transition_elements'])} & "
            f"{float(row['hole_area_error']):.3e} & "
            f"{float(row['hole_boundary_error']):.3e} & "
            f"{float(row['right_reaction']):.3e} & "
            f"{float(row['max_hole_vm_over_nominal']):.3f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
