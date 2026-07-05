from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from visualize_node_connectivity_input import boundary_points, style  # noqa: E402

INPUT_OUT = ROOT / "inputs"
DATA_OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"
PYTHON = sys.executable

RI = 0.0125
A = 0.03
LOWER = np.asarray([0.03, 0.03], dtype=float)
UPPER = np.asarray([0.03, 0.20], dtype=float)
RIGHT = np.asarray([0.20, 0.03], dtype=float)


class MeshBuilder:
    def __init__(self) -> None:
        self.nodes: list[tuple[float, float]] = []
        self.node_map: dict[tuple[float, float], int] = {}
        self.elements: list[tuple[str, tuple[int, ...]]] = []

    def add_node(self, point: np.ndarray | tuple[float, float]) -> int:
        x, y = np.asarray(point, dtype=float)
        key = (round(float(x), 12), round(float(y), 12))
        if key not in self.node_map:
            self.node_map[key] = len(self.nodes) + 1
            self.nodes.append((float(x), float(y)))
        return self.node_map[key]

    def add_element(self, kind: str, points: list[np.ndarray]) -> None:
        self.elements.append((kind, tuple(self.add_node(point) for point in points)))

    @property
    def node_dict(self) -> dict[int, tuple[float, float]]:
        return {index: point for index, point in enumerate(self.nodes, start=1)}


def main() -> None:
    args = parse_args()
    INPUT_OUT.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)

    for n in args.N:
        swept = build_full_strap("swept", n)
        hybrid = build_full_strap("hybrid", n)

        swept_txt = INPUT_OUT / f"strap_full_n{n}_swept_q4_node_connectivity.txt"
        hybrid_txt = INPUT_OUT / f"strap_full_n{n}_hybrid_as6_c5_node_connectivity.txt"
        combined_txt = INPUT_OUT / f"strap_full_n{n}_node_connectivity_input.txt"

        swept_block = format_deck(f"strap_full_swept_q4_n{n}", swept, n)
        hybrid_block = format_deck(f"strap_full_hybrid_as6_c5_n{n}", hybrid, n)
        swept_txt.write_text(swept_block, encoding="utf-8")
        hybrid_txt.write_text(hybrid_block, encoding="utf-8")
        combined_txt.write_text(swept_block + "\n\n" + hybrid_block, encoding="utf-8")

        write_csv(DATA_OUT / f"strap_full_n{n}_swept_q4_nodes.csv", swept.nodes, "nodes")
        write_csv(DATA_OUT / f"strap_full_n{n}_swept_q4_elements.csv", swept.elements, "elements")
        write_csv(DATA_OUT / f"strap_full_n{n}_hybrid_as6_c5_nodes.csv", hybrid.nodes, "nodes")
        write_csv(DATA_OUT / f"strap_full_n{n}_hybrid_as6_c5_elements.csv", hybrid.elements, "elements")

        draw_full_model(swept, hybrid, DATA_OUT / f"strap_full_n{n}_model", n)

        if args.check:
            subprocess.run(
                [
                    PYTHON,
                    str(ROOT / "examples" / "check_exported_node_connectivity_input.py"),
                    "--input",
                    str(combined_txt),
                ],
                cwd=str(ROOT),
                check=True,
            )
            subprocess.run(
                [
                    PYTHON,
                    str(ROOT / "examples" / "visualize_node_connectivity_input.py"),
                    "--input",
                    str(combined_txt),
                    "--output",
                    str(DATA_OUT / f"strap_full_n{n}_node_connectivity_input"),
                ],
                cwd=str(ROOT),
                check=True,
            )

        print(combined_txt)
        print(swept_txt)
        print(hybrid_txt)
        print(DATA_OUT / f"strap_full_n{n}_model.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a clean full-strap N=2 swept-Q4 and Q4+C5/AS6 model.")
    parser.add_argument("--N", nargs="+", type=int, default=[2], help="Topology segment counts to export.")
    parser.add_argument("--check", action="store_true", help="Run connectivity checks and labeled visualization.")
    return parser.parse_args()


def build_full_strap(mode: str, n: int) -> MeshBuilder:
    if mode not in {"swept", "hybrid"}:
        raise ValueError("mode must be 'swept' or 'hybrid'")
    if n < 2:
        raise ValueError("N must be at least 2")
    mesh = MeshBuilder()
    if mode == "swept":
        add_lower_swept_q4_patch(mesh, n)
        add_transformed_end_patch(mesh, center=UPPER, rotation=0.5 * math.pi, mode="swept", n=n)
        add_transformed_end_patch(mesh, center=RIGHT, rotation=0.0, mode="swept", n=n)
    else:
        add_lower_hybrid_c5_patch(mesh, n)
        add_transformed_end_patch(mesh, center=UPPER, rotation=0.5 * math.pi, mode="hybrid", n=n)
        add_transformed_end_patch(mesh, center=RIGHT, rotation=0.0, mode="hybrid", n=n)
    add_conforming_arm_grids(mesh, n)
    return mesh


def add_lower_hybrid_c5_patch(mesh: MeshBuilder, n: int) -> None:
    angles = np.linspace(0.0, 2.0 * math.pi, 4 * n + 1)
    for theta0, theta2 in zip(angles[:-1], angles[1:]):
        theta1 = 0.5 * (theta0 + theta2)
        mesh.add_element(
            "C5",
            [
                circle_point(LOWER, RI, theta0),
                circle_point(LOWER, RI, theta1),
                circle_point(LOWER, RI, theta2),
                square_intersection(LOWER, A, theta2),
                square_intersection(LOWER, A, theta0),
            ],
        )


def add_lower_swept_q4_patch(mesh: MeshBuilder, n: int) -> None:
    angles = np.linspace(0.0, 2.0 * math.pi, 4 * n + 1)
    for theta0, theta1 in zip(angles[:-1], angles[1:]):
        mesh.add_element(
            "Q4",
            [
                circle_point(LOWER, RI, theta0),
                square_intersection(LOWER, A, theta0),
                square_intersection(LOWER, A, theta1),
                circle_point(LOWER, RI, theta1),
            ],
        )


def add_transformed_end_patch(mesh: MeshBuilder, *, center: np.ndarray, rotation: float, mode: str, n: int) -> None:
    nodes, elements = normalized_end_topology(mode, n)
    for kind, conn in elements:
        mesh.add_element(kind, [transform_end_node(np.asarray(nodes[node_id], dtype=float), center, rotation) for node_id in conn])


def normalized_end_topology(mode: str, n: int) -> tuple[dict[int, tuple[float, float]], list[tuple[str, tuple[int, ...]]]]:
    nodes: list[tuple[float, float]] = []
    node_map: dict[tuple[float, float], int] = {}
    elements: list[tuple[str, tuple[int, ...]]] = []

    def add(point: np.ndarray) -> int:
        key = (round(float(point[0]), 12), round(float(point[1]), 12))
        if key not in node_map:
            node_map[key] = len(nodes) + 1
            nodes.append((float(point[0]), float(point[1])))
        return node_map[key]

    def local_circle(radius: float, theta: float) -> np.ndarray:
        return radius * np.asarray([math.cos(theta), math.sin(theta)], dtype=float)

    def local_square(theta: float) -> np.ndarray:
        return square_intersection(np.zeros(2, dtype=float), 2.0, theta)

    right_angles = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n + 1)
    for theta0, theta2 in zip(right_angles[:-1], right_angles[1:]):
        theta1 = 0.5 * (theta0 + theta2)
        if mode == "hybrid":
            conn = (
                add(local_circle(1.0, theta0)),
                add(local_circle(2.0, theta0)),
                add(local_circle(1.0, theta1)),
                add(local_circle(2.0, theta1)),
                add(local_circle(1.0, theta2)),
                add(local_circle(2.0, theta2)),
            )
            elements.append(("AS6", conn))
        else:
            conn = (
                add(local_circle(1.0, theta0)),
                add(local_circle(2.0, theta0)),
                add(local_circle(2.0, theta2)),
                add(local_circle(1.0, theta2)),
            )
            elements.append(("Q4", conn))

    left_angles = np.linspace(0.5 * math.pi, 1.5 * math.pi, 2 * n + 1)
    for theta0, theta2 in zip(left_angles[:-1], left_angles[1:]):
        theta1 = 0.5 * (theta0 + theta2)
        if mode == "hybrid":
            conn = (
                add(local_circle(1.0, theta0)),
                add(local_circle(1.0, theta1)),
                add(local_circle(1.0, theta2)),
                add(local_square(theta2)),
                add(local_square(theta0)),
            )
            elements.append(("C5", conn))
        else:
            conn = (
                add(local_circle(1.0, theta0)),
                add(local_square(theta0)),
                add(local_square(theta2)),
                add(local_circle(1.0, theta2)),
            )
            elements.append(("Q4", conn))
    return {index: point for index, point in enumerate(nodes, start=1)}, elements


def transform_end_node(point: np.ndarray, center: np.ndarray, rotation: float) -> np.ndarray:
    radius = float(np.linalg.norm(point))
    if abs(radius - 1.0) <= 1.0e-8:
        scale = RI
    else:
        scale = A / 2.0
    c = math.cos(rotation)
    s = math.sin(rotation)
    rotated = np.asarray([c * point[0] - s * point[1], s * point[0] + c * point[1]], dtype=float)
    return center + scale * rotated


def add_q4_grid(mesh: MeshBuilder, *, x_values, y_values) -> None:
    xs = [float(value) for value in x_values]
    ys = [float(value) for value in y_values]
    ids = np.empty((len(ys), len(xs)), dtype=int)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            ids[iy, ix] = mesh.add_node((x, y))
    for iy in range(len(ys) - 1):
        for ix in range(len(xs) - 1):
            mesh.elements.append(("Q4", (int(ids[iy, ix]), int(ids[iy, ix + 1]), int(ids[iy + 1, ix + 1]), int(ids[iy + 1, ix]))))


def add_conforming_arm_grids(mesh: MeshBuilder, n: int) -> None:
    vertical_x = coordinates_on_horizontal_interfaces(mesh, y_values=(0.06, 0.17), x_range=(0.0, 0.06))
    vertical_y = np.linspace(0.06, 0.17, 2 * n + 1)
    horizontal_x = np.linspace(0.06, 0.17, 2 * n + 1)
    horizontal_y = coordinates_on_vertical_interfaces(mesh, x_values=(0.06, 0.17), y_range=(0.0, 0.06))
    add_q4_grid(mesh, x_values=vertical_x, y_values=vertical_y)
    add_q4_grid(mesh, x_values=horizontal_x, y_values=horizontal_y)


def coordinates_on_horizontal_interfaces(mesh: MeshBuilder, *, y_values: tuple[float, ...], x_range: tuple[float, float]) -> list[float]:
    coords = {round(x_range[0], 12), round(0.03, 12), round(x_range[1], 12)}
    for x, y in mesh.nodes:
        if x_range[0] - 1.0e-10 <= x <= x_range[1] + 1.0e-10 and any(abs(y - value) <= 1.0e-10 for value in y_values):
            coords.add(round(float(x), 12))
    return sorted(float(value) for value in coords)


def coordinates_on_vertical_interfaces(mesh: MeshBuilder, *, x_values: tuple[float, ...], y_range: tuple[float, float]) -> list[float]:
    coords = {round(y_range[0], 12), round(0.03, 12), round(y_range[1], 12)}
    for x, y in mesh.nodes:
        if y_range[0] - 1.0e-10 <= y <= y_range[1] + 1.0e-10 and any(abs(x - value) <= 1.0e-10 for value in x_values):
            coords.add(round(float(y), 12))
    return sorted(float(value) for value in coords)


def circle_point(center: np.ndarray, radius: float, theta: float) -> np.ndarray:
    return center + radius * np.asarray([math.cos(theta), math.sin(theta)], dtype=float)


def square_intersection(center: np.ndarray, half_width: float, theta: float) -> np.ndarray:
    direction = np.asarray([math.cos(theta), math.sin(theta)], dtype=float)
    scale = half_width / max(abs(float(direction[0])), abs(float(direction[1])))
    return center + scale * direction


def format_deck(mesh_name: str, mesh: MeshBuilder, n: int) -> str:
    counts: dict[str, int] = {}
    for kind, _ in mesh.elements:
        counts[kind] = counts.get(kind, 0) + 1
    lines = [
        f"# mesh = {mesh_name}",
        "# node_id and element connectivity are 1-based.",
        "# full strap N=2 model built from the corrected local end topology.",
        "[meta]",
        f"N = {n}",
        f"hole_radius = {RI:.12g}",
        f"arm_half_width = {A:.12g}",
        f"node_count = {len(mesh.nodes)}",
        f"element_count = {len(mesh.elements)}",
    ]
    for kind, count in sorted(counts.items()):
        lines.append(f"{kind}_elements = {count}")
    lines += ["", "[nodes]", "# node_id, x, y"]
    for node_id, (x, y) in enumerate(mesh.nodes, start=1):
        lines.append(f"{node_id}, {x:.12g}, {y:.12g}")
    lines += ["", "[elements]", "# element_id, kind, node_ids"]
    for element_id, (kind, conn) in enumerate(mesh.elements, start=1):
        lines.append(f"{element_id}, {kind}, {' '.join(str(node) for node in conn)}")
    return "\n".join(lines) + "\n"


def write_csv(path: Path, data, kind: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if kind == "nodes":
            writer.writerow(["node_id", "x", "y"])
            for node_id, (x, y) in enumerate(data, start=1):
                writer.writerow([node_id, x, y])
        else:
            writer.writerow(["element_id", "kind", "node_ids_1_based"])
            for element_id, (element_kind, conn) in enumerate(data, start=1):
                writer.writerow([element_id, element_kind, " ".join(str(node) for node in conn)])


def draw_full_model(swept: MeshBuilder, hybrid: MeshBuilder, stem: Path, n: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.5), constrained_layout=True)
    draw_mesh(axes[0], swept, f"full strap swept Q4, N={n}")
    draw_mesh(axes[1], hybrid, f"full strap Q4 + C5/AS6, N={n}")
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-0.012, 0.235)
        ax.set_ylim(-0.012, 0.235)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_mesh(ax, mesh: MeshBuilder, title: str) -> None:
    ax.set_title(f"{title}\n{len(mesh.nodes)} nodes, {len(mesh.elements)} elems", fontsize=9)
    nodes = mesh.node_dict
    for kind, conn in mesh.elements:
        points = boundary_points(nodes, kind, conn)
        face, edge = cell_style(kind)
        ax.fill(points[:, 0], points[:, 1], facecolor=face, edgecolor=edge, linewidth=0.42)
    draw_reference_boundaries(ax)


def cell_style(kind: str) -> tuple[str, str]:
    face, edge = style(kind)
    if kind == "Q4":
        return "#ffffff", "#8d8d8d"
    return face, edge


def draw_reference_boundaries(ax) -> None:
    theta_full = np.linspace(0.0, 2.0 * math.pi, 200)
    for center in (LOWER, UPPER, RIGHT):
        ax.plot(center[0] + RI * np.cos(theta_full), center[1] + RI * np.sin(theta_full), color="black", linewidth=0.55)
    theta_top = np.linspace(0.0, math.pi, 120)
    ax.plot(UPPER[0] + A * np.cos(theta_top), UPPER[1] + A * np.sin(theta_top), color="black", linewidth=0.55)
    theta_right = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 120)
    ax.plot(RIGHT[0] + A * np.cos(theta_right), RIGHT[1] + A * np.sin(theta_right), color="black", linewidth=0.55)


if __name__ == "__main__":
    main()
