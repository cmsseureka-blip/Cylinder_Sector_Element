from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from run_fig16_tool_jig_comparison import MixedMesh, build_tool_jig_mesh  # noqa: E402


INPUT_OUT = ROOT / "inputs"
DATA_OUT = ROOT / "output" / "fig16_tool_jig"


EDGE_PAIRS = {
    "Q4": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "T5": ((0, 1), (1, 2), (2, 4), (4, 3), (3, 0)),
}


def main() -> None:
    INPUT_OUT.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)

    meshes = {
        "all_q4": build_tool_jig_mesh("all_q4", 2),
        "hybrid_t5": build_tool_jig_mesh("hybrid", 2),
    }

    blocks = {
        name: format_deck(mesh_name=f"fig16_tool_jig_{name}_n2", mode=name, mesh=mesh)
        for name, mesh in meshes.items()
    }

    all_q4_txt = INPUT_OUT / "fig16_tool_jig_n2_all_q4_node_connectivity.txt"
    hybrid_txt = INPUT_OUT / "fig16_tool_jig_n2_hybrid_t5_node_connectivity.txt"
    combined_txt = INPUT_OUT / "fig16_tool_jig_n2_node_connectivity_input.txt"
    audit_txt = DATA_OUT / "fig16_tool_jig_n2_node_connectivity_audit.txt"

    all_q4_txt.write_text(blocks["all_q4"], encoding="utf-8")
    hybrid_txt.write_text(blocks["hybrid_t5"], encoding="utf-8")
    combined_txt.write_text(blocks["all_q4"] + "\n\n" + blocks["hybrid_t5"], encoding="utf-8")

    for name, mesh in meshes.items():
        write_node_csv(DATA_OUT / f"fig16_tool_jig_n2_{name}_nodes.csv", mesh)
        write_element_csv(DATA_OUT / f"fig16_tool_jig_n2_{name}_elements.csv", mesh)

    audit_lines = ["Fig. 16 tool-jig N=2 node/connectivity export"]
    for name, mesh in meshes.items():
        audit = audit_mesh(mesh)
        audit_lines.extend(
            [
                f"{name}: {'PASS' if audit['status'] else 'FAIL'}",
                f"  nodes={len(mesh.nodes)}, elements={len(mesh.elements)}, kinds={kind_counts(mesh)}",
                (
                    "  bad_refs={bad_refs}, repeats={repeated_nodes}, unknown={unknown_kinds}, "
                    "wrong_arity={wrong_arity}, over_edges={over_edges}, hanging_edges={hanging_edges}"
                ).format(**audit),
            ]
        )
    audit_txt.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    print(combined_txt)
    print(all_q4_txt)
    print(hybrid_txt)
    print(audit_txt)


def format_deck(*, mesh_name: str, mode: str, mesh: MixedMesh) -> str:
    counts = kind_counts(mesh)
    lines = [
        f"# mesh = {mesh_name}",
        "# node_id and element connectivity are 1-based.",
        "# coordinates use the Fig. 16 tool-jig 2D model units from the current script.",
        "# geometry: length=25, height=9, slot radius=2, slot centers=(5,4.5) and (20,4.5).",
        "[meta]",
        "N = 2",
        f"mode = {mode}",
        f"node_count = {len(mesh.nodes)}",
        f"element_count = {len(mesh.elements)}",
    ]
    for kind, count in sorted(counts.items()):
        lines.append(f"{kind}_elements = {count}")
    lines.extend(
        [
            "",
            "[nodes]",
            "# node_id, x, y",
        ]
    )
    for node_id, (x, y) in enumerate(mesh.nodes, start=1):
        lines.append(f"{node_id}, {float(x):.12g}, {float(y):.12g}")

    lines.extend(
        [
            "",
            "[elements]",
            "# element_id, kind, node_ids",
        ]
    )
    parameter_lines = ["", "[element_parameters]", "# element_id, angle, s_mid"]
    has_parameters = False
    for element_id, element in enumerate(mesh.elements, start=1):
        node_ids = " ".join(str(node + 1) for node in element.conn)
        lines.append(f"{element_id}, {element.kind}, {node_ids}")
        if element.angle is not None or element.s_mid is not None:
            has_parameters = True
            angle = "" if element.angle is None else f"{float(element.angle):.16g}"
            s_mid = "" if element.s_mid is None else f"{float(element.s_mid):.16g}"
            parameter_lines.append(f"{element_id}, {angle}, {s_mid}")
    if has_parameters:
        lines.extend(parameter_lines)
    return "\n".join(lines) + "\n"


def write_node_csv(path: Path, mesh: MixedMesh) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["node_id", "x", "y"])
        for node_id, (x, y) in enumerate(mesh.nodes, start=1):
            writer.writerow([node_id, float(x), float(y)])


def write_element_csv(path: Path, mesh: MixedMesh) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["element_id", "kind", "node_ids_1_based", "angle", "s_mid"])
        for element_id, element in enumerate(mesh.elements, start=1):
            writer.writerow(
                [
                    element_id,
                    element.kind,
                    " ".join(str(node + 1) for node in element.conn),
                    "" if element.angle is None else float(element.angle),
                    "" if element.s_mid is None else float(element.s_mid),
                ]
            )


def kind_counts(mesh: MixedMesh) -> dict[str, int]:
    counts: dict[str, int] = {}
    for element in mesh.elements:
        counts[element.kind] = counts.get(element.kind, 0) + 1
    return counts


def audit_mesh(mesh: MixedMesh) -> dict[str, int | bool]:
    node_count = len(mesh.nodes)
    bad_refs = 0
    repeated_nodes = 0
    unknown_kinds = 0
    wrong_arity = 0
    edge_count: dict[tuple[int, int], int] = {}
    for element in mesh.elements:
        if any(node < 0 or node >= node_count for node in element.conn):
            bad_refs += 1
        if len(set(element.conn)) != len(element.conn):
            repeated_nodes += 1
        if element.kind not in EDGE_PAIRS:
            unknown_kinds += 1
            continue
        max_index = max(max(edge) for edge in EDGE_PAIRS[element.kind])
        if len(element.conn) <= max_index:
            wrong_arity += 1
            continue
        for a, b in EDGE_PAIRS[element.kind]:
            edge = tuple(sorted((element.conn[a], element.conn[b])))
            edge_count[edge] = edge_count.get(edge, 0) + 1
    over_edges = sum(1 for count in edge_count.values() if count > 2)
    hanging_edges = count_hanging_edges(mesh, edge_count)
    status = bad_refs == repeated_nodes == unknown_kinds == wrong_arity == over_edges == hanging_edges == 0
    return {
        "status": status,
        "bad_refs": bad_refs,
        "repeated_nodes": repeated_nodes,
        "unknown_kinds": unknown_kinds,
        "wrong_arity": wrong_arity,
        "over_edges": over_edges,
        "hanging_edges": hanging_edges,
    }


def count_hanging_edges(mesh: MixedMesh, edge_count: dict[tuple[int, int], int]) -> int:
    def point_on_segment(point, a, b, tol: float = 2e-8) -> bool:
        ab = b - a
        denom = float(ab @ ab)
        if denom < tol:
            return False
        tau = float((point - a) @ ab / denom)
        if tau <= tol or tau >= 1.0 - tol:
            return False
        closest = a + tau * ab
        return float(((point - closest) @ (point - closest)) ** 0.5) <= tol * max(1.0, float((ab @ ab) ** 0.5))

    hanging = 0
    for a_node, b_node in edge_count:
        a = mesh.nodes[a_node]
        b = mesh.nodes[b_node]
        for node_id, point in enumerate(mesh.nodes):
            if node_id in (a_node, b_node):
                continue
            if point_on_segment(point, a, b):
                hanging += 1
                break
    return hanging


if __name__ == "__main__":
    main()
