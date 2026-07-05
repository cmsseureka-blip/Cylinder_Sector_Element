from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.run_fig16_tool_jig_comparison import (  # noqa: E402
    Element,
    MixedMesh,
    element_polygon,
)

OUT = ROOT / "output" / "fig16_tool_jig"


def append_line(points: list[np.ndarray], start: np.ndarray, end: np.ndarray, divisions: int) -> None:
    if not points:
        points.append(start.astype(float))
    for i in range(1, divisions + 1):
        points.append((start + (end - start) * (i / divisions)).astype(float))


def append_arc(
    points: list[np.ndarray],
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    divisions: int,
) -> None:
    if not points:
        points.append(center + radius * np.array([np.cos(theta_start), np.sin(theta_start)]))
    for i in range(1, divisions + 1):
        theta = theta_start + (theta_end - theta_start) * (i / divisions)
        points.append(center + radius * np.array([np.cos(theta), np.sin(theta)]))


def loop_without_duplicate_end(points: list[np.ndarray]) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if np.linalg.norm(array[0] - array[-1]) < 1e-12:
        array = array[:-1]
    return array


def build_paper_style_swept_mesh(
    *,
    n_radial: int = 2,
    use_c5: bool = False,
) -> MixedMesh:
    if n_radial < 1:
        raise ValueError("n_radial must be positive")
    n_straight = 6 * n_radial
    n_cap = 2 * n_radial
    length = 0.30
    height = 0.09
    radius = 0.02
    y_mid = 0.045
    left_center = np.array([0.05, y_mid])
    right_center = np.array([0.25, y_mid])

    inner: list[np.ndarray] = []
    segment_info: list[dict[str, float | np.ndarray | str]] = []
    append_line(inner, np.array([0.05, y_mid + radius]), np.array([0.25, y_mid + radius]), n_straight)
    segment_info.extend({"kind": "line"} for _ in range(n_straight))
    append_arc(inner, right_center, radius, 0.5 * np.pi, -0.5 * np.pi, n_cap)
    for i in range(n_cap):
        t0 = 0.5 * np.pi + (-np.pi) * (i / n_cap)
        t1 = 0.5 * np.pi + (-np.pi) * ((i + 1) / n_cap)
        segment_info.append({"kind": "arc", "center": right_center, "theta0": t0, "theta1": t1})
    append_line(inner, np.array([0.25, y_mid - radius]), np.array([0.05, y_mid - radius]), n_straight)
    segment_info.extend({"kind": "line"} for _ in range(n_straight))
    append_arc(inner, left_center, radius, -0.5 * np.pi, -1.5 * np.pi, n_cap)
    for i in range(n_cap):
        t0 = -0.5 * np.pi + (-np.pi) * (i / n_cap)
        t1 = -0.5 * np.pi + (-np.pi) * ((i + 1) / n_cap)
        segment_info.append({"kind": "arc", "center": left_center, "theta0": t0, "theta1": t1})
    inner_loop = loop_without_duplicate_end(inner)

    outer: list[np.ndarray] = []
    append_line(outer, np.array([0.0, height]), np.array([length, height]), n_straight)
    append_line(outer, np.array([length, height]), np.array([length, 0.0]), n_cap)
    append_line(outer, np.array([length, 0.0]), np.array([0.0, 0.0]), n_straight)
    append_line(outer, np.array([0.0, 0.0]), np.array([0.0, height]), n_cap)
    outer_loop = loop_without_duplicate_end(outer)

    if len(inner_loop) != len(outer_loop):
        raise RuntimeError("inner and outer swept loops must have the same number of points")
    if len(inner_loop) != len(segment_info):
        raise RuntimeError("segment metadata must match the swept loop")

    layers = []
    for k in range(n_radial + 1):
        eta = k / n_radial
        layers.append((1.0 - eta) * inner_loop + eta * outer_loop)
    nodes_list = [tuple(point) for point in np.vstack(layers)]

    def add_node(point: np.ndarray) -> int:
        key = (round(float(point[0]), 12), round(float(point[1]), 12))
        for idx, existing in enumerate(nodes_list):
            if (round(float(existing[0]), 12), round(float(existing[1]), 12)) == key:
                return idx
        nodes_list.append((float(point[0]), float(point[1])))
        return len(nodes_list) - 1

    n_loop = len(inner_loop)
    elements: list[Element] = []
    for k in range(n_radial):
        for i in range(n_loop):
            j = (i + 1) % n_loop
            if use_c5 and k == 0 and segment_info[i]["kind"] == "arc":
                theta0 = float(segment_info[i]["theta0"])
                theta1 = float(segment_info[i]["theta1"])
                center = np.asarray(segment_info[i]["center"], dtype=float)
                mid = center + radius * np.array([np.cos(0.5 * (theta0 + theta1)), np.sin(0.5 * (theta0 + theta1))])
                mid_node = add_node(mid)
                # The loop itself is clockwise on the rounded caps.  The T5
                # basis is stored with a positive angular span, so the curved
                # side and its corresponding outer side are reversed here.
                elements.append(
                    Element(
                        "T5",
                        (
                            k * n_loop + j,
                            mid_node,
                            k * n_loop + i,
                            (k + 1) * n_loop + j,
                            (k + 1) * n_loop + i,
                        ),
                        abs(theta1 - theta0),
                    )
                )
            else:
                elements.append(
                    Element(
                        "Q4",
                        (
                            k * n_loop + i,
                            k * n_loop + j,
                            (k + 1) * n_loop + j,
                            (k + 1) * n_loop + i,
                        ),
                    ),
                )
    return MixedMesh(
        nodes=np.asarray(nodes_list, dtype=float),
        elements=tuple(elements),
        metadata={
            "mode": "paper_style_c5" if use_c5 else "paper_style_swept_q4",
            "N": n_radial,
            "length": length,
            "height": height,
            "radius": radius,
            "n_straight": n_straight,
            "n_cap": n_cap,
        },
    )


def audit_q4_mesh(mesh: MixedMesh) -> dict[str, int]:
    def point_on_segment(point: np.ndarray, a: np.ndarray, b: np.ndarray, tol: float = 2e-8) -> bool:
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < tol:
            return False
        tau = float(np.dot(point - a, ab) / denom)
        if tau <= tol or tau >= 1.0 - tol:
            return False
        closest = a + tau * ab
        return np.linalg.norm(point - closest) <= tol * max(1.0, np.linalg.norm(ab))

    edge_count: dict[tuple[int, int], int] = {}
    repeated = 0
    bad_refs = 0
    for element in mesh.elements:
        conn = tuple(element.conn)
        if len(set(conn)) != len(conn):
            repeated += 1
        if any(node < 0 or node >= len(mesh.nodes) for node in conn):
            bad_refs += 1
        if element.kind == "Q4":
            edges = ((conn[0], conn[1]), (conn[1], conn[2]), (conn[2], conn[3]), (conn[3], conn[0]))
        elif element.kind == "T5":
            edges = ((conn[0], conn[2]), (conn[2], conn[4]), (conn[4], conn[3]), (conn[3], conn[0]))
        else:
            edges = ()
        for a, b in edges:
            key = tuple(sorted((a, b)))
            edge_count[key] = edge_count.get(key, 0) + 1
    hanging = 0
    for a, b in edge_count:
        pa = mesh.nodes[a]
        pb = mesh.nodes[b]
        for node, point in enumerate(mesh.nodes):
            if node in (a, b):
                continue
            if point_on_segment(point, pa, pb):
                hanging += 1
                break
    return {
        "q4": sum(1 for element in mesh.elements if element.kind == "Q4"),
        "c5": sum(1 for element in mesh.elements if element.kind == "T5"),
        "non_q4": sum(1 for element in mesh.elements if element.kind != "Q4"),
        "bad_refs": bad_refs,
        "repeated": repeated,
        "over_connected": sum(1 for count in edge_count.values() if count > 2),
        "hanging": hanging,
    }


def draw_mesh(ax, mesh: MixedMesh, title: str) -> None:
    for element in mesh.elements:
        polygon = element_polygon(mesh, element)
        if element.kind == "T5":
            face = "#d9ecff"
            edge = "#2b6cb0"
            lw = 0.55
        else:
            face = "#ffffff"
            edge = "#626262"
            lw = 0.42
        ax.add_patch(
            Polygon(
                polygon,
                closed=True,
                facecolor=face,
                edgecolor=edge,
                lw=lw,
                zorder=2,
            )
        )
    ax.plot([0.0, 0.30], [0.09, 0.09], color="#c0392b", lw=1.7, zorder=4)
    ax.plot([0.0, 0.0], [0.0, 0.09], color="#2c3e50", lw=1.7, zorder=4)
    ax.set_title(title, fontsize=10, pad=4)
    ax.set_aspect("equal")
    ax.set_xlim(-0.006, 0.306)
    ax.set_ylim(-0.006, 0.096)
    ax.set_xlabel("x [m]", fontsize=9)
    ax.set_ylabel("y [m]", fontsize=9)
    ax.tick_params(labelsize=8)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    meshes = {
        ("q4", 1): build_paper_style_swept_mesh(n_radial=1, use_c5=False),
        ("c5", 1): build_paper_style_swept_mesh(n_radial=1, use_c5=True),
        ("q4", 2): build_paper_style_swept_mesh(n_radial=2, use_c5=False),
        ("c5", 2): build_paper_style_swept_mesh(n_radial=2, use_c5=True),
    }

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.0), constrained_layout=True)
    draw_mesh(axes[0, 0], meshes[("q4", 1)], "swept Q4, N=1")
    draw_mesh(axes[0, 1], meshes[("c5", 1)], "Q4 + C5, N=1")
    draw_mesh(axes[1, 0], meshes[("q4", 2)], "swept Q4, N=2")
    draw_mesh(axes[1, 1], meshes[("c5", 2)], "Q4 + C5, N=2")
    fig.savefig(OUT / "fig16_tool_jig_swept_q4_c5_coarse_levels.png", dpi=300)
    fig.savefig(OUT / "fig16_tool_jig_swept_q4_c5_coarse_levels.pdf")
    plt.close(fig)

    for n_radial in (1, 2):
        mesh_c5 = meshes[("c5", n_radial)]
        fig, ax = plt.subplots(figsize=(8.4, 3.0), constrained_layout=True)
        draw_mesh(ax, mesh_c5, f"Tool jig Q4 + C5 mesh, N={n_radial}")
        fig.savefig(OUT / f"fig16_tool_jig_swept_q4_c5_N{n_radial}.png", dpi=300)
        fig.savefig(OUT / f"fig16_tool_jig_swept_q4_c5_N{n_radial}.pdf")
        plt.close(fig)

    mesh = meshes[("q4", 2)]
    fig, ax = plt.subplots(figsize=(8.4, 3.0), constrained_layout=True)
    draw_mesh(ax, mesh, f"Tool jig Q4 mesh, N={mesh.metadata['N']}")
    fig.savefig(OUT / "fig16_tool_jig_swept_q4_only_coarse.png", dpi=300)
    fig.savefig(OUT / "fig16_tool_jig_swept_q4_only_coarse.pdf")
    plt.close(fig)

    report = ["Fig. 16 swept Q4 / Q4+C5 coarse mesh audit"]
    for (kind, n_radial), current_mesh in meshes.items():
        audit = audit_q4_mesh(current_mesh)
        label = f"{kind}, N={n_radial}"
        report.extend(
            [
                label,
                f"  nodes = {len(current_mesh.nodes)}",
                f"  dofs = {2 * len(current_mesh.nodes)}",
                f"  elements = {len(current_mesh.elements)}",
                f"  q4 = {audit['q4']}",
                f"  c5 = {audit['c5']}",
                f"  non_q4 = {audit['non_q4']}",
                f"  bad_refs = {audit['bad_refs']}",
                f"  repeated_nodes = {audit['repeated']}",
                f"  over_connected_edges = {audit['over_connected']}",
                f"  hanging_edges = {audit['hanging']}",
            ]
        )
    (OUT / "fig16_tool_jig_swept_q4_c5_coarse_levels_audit.txt").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
