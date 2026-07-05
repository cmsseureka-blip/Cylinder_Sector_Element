from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from draw_strap_swept_q4_vs_hybrid_mesh import audit_q4_mesh, build_swept_q4_mesh  # noqa: E402
from run_strap_uniform_q4_cutcell_study import MODES, build_uniform_q4_cutcell_strap  # noqa: E402
from strap_input import DEFAULT_INPUT, MeshLevel, load_strap_input  # noqa: E402

OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"


EDGE_PAIRS = {
    "Q4": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "AS6": ((0, 1), (1, 3), (3, 5), (5, 4), (4, 2), (2, 0)),
    "C5": ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0)),
}


def main() -> None:
    args = parse_args()
    config = load_strap_input(args.input)
    OUT.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, int | float | str]] = []
    for source, levels in (("mesh_level", config.mesh_levels), ("solve_level", config.solve_levels)):
        for level in levels:
            rows.extend(audit_level(source, level))

    csv_path = OUT / "strap_mesh_input_audit.csv"
    txt_path = OUT / "strap_mesh_input_audit.txt"
    write_csv(rows, csv_path)
    write_report(rows, txt_path, args.input)
    print_report(rows, args.input)
    print(csv_path)
    print(txt_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate strap mesh input and mesh connectivity.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to a key-value text input file.",
    )
    return parser.parse_args()


def audit_level(source: str, level: MeshLevel) -> list[dict[str, int | float | str]]:
    swept = build_swept_q4_mesh(level.n, target_h=level.target_h)
    swept_audit = audit_q4_mesh(swept)
    hybrid = build_uniform_q4_cutcell_strap(level.n, mode=MODES[1], target_h=level.target_h)
    hybrid_audit = audit_solver_mesh(hybrid)

    return [
        {
            "source": source,
            "level": level.label,
            "mesh": "swept_q4",
            "N": level.n,
            "target_h": level.target_h,
            "nodes": len(swept.nodes),
            "elements": len(swept.elements),
            "q4_elements": len(swept.elements),
            "c5_elements": 0,
            "as6_elements": 0,
            "over_connected_edges": swept_audit["over_connected_edges"],
            "hanging_edges": swept_audit["hanging_edges"],
            "unknown_element_kinds": 0,
        },
        {
            "source": source,
            "level": level.label,
            "mesh": "hybrid_as6_c5",
            "N": level.n,
            "target_h": level.target_h,
            "nodes": len(hybrid.nodes),
            "elements": len(hybrid.elements),
            "q4_elements": count_kind(hybrid, "Q4"),
            "c5_elements": count_kind(hybrid, "C5"),
            "as6_elements": count_kind(hybrid, "AS6"),
            "over_connected_edges": hybrid_audit["over_connected_edges"],
            "hanging_edges": hybrid_audit["hanging_edges"],
            "unknown_element_kinds": hybrid_audit["unknown_element_kinds"],
        },
    ]


def audit_solver_mesh(mesh) -> dict[str, int]:
    nodes = np.asarray(mesh.nodes, dtype=float)
    edge_count: collections.Counter[tuple[int, int]] = collections.Counter()
    unknown = 0
    for element in mesh.elements:
        pairs = EDGE_PAIRS.get(element.kind)
        if pairs is None:
            unknown += 1
            pairs = tuple((i, (i + 1) % len(element.conn)) for i in range(len(element.conn)))
        for a, b in pairs:
            edge_count[tuple(sorted((int(element.conn[a]), int(element.conn[b]))))] += 1

    hanging = count_hanging_nodes(nodes, list(edge_count.keys()))
    return {
        "over_connected_edges": sum(1 for count in edge_count.values() if count > 2),
        "hanging_edges": hanging,
        "unknown_element_kinds": unknown,
    }


def count_hanging_nodes(nodes: np.ndarray, edges: list[tuple[int, int]]) -> int:
    hanging = 0
    for a_id, b_id in edges:
        a = nodes[a_id]
        b = nodes[b_id]
        segment = b - a
        length2 = float(np.dot(segment, segment))
        if length2 <= 1.0e-24:
            continue
        lo = np.minimum(a, b) - 1.0e-8
        hi = np.maximum(a, b) + 1.0e-8
        candidates = np.where(
            (nodes[:, 0] >= lo[0])
            & (nodes[:, 0] <= hi[0])
            & (nodes[:, 1] >= lo[1])
            & (nodes[:, 1] <= hi[1])
        )[0]
        length = length2**0.5
        for node_id in candidates:
            node = int(node_id)
            if node in (a_id, b_id):
                continue
            point = nodes[node]
            cross = abs(float(segment[0] * (point[1] - a[1]) - segment[1] * (point[0] - a[0]))) / length
            dot = float(np.dot(point - a, segment))
            if cross <= 1.0e-8 and 1.0e-8 < dot < length2 - 1.0e-8:
                hanging += 1
                break
    return hanging


def count_kind(mesh, kind: str) -> int:
    return sum(1 for element in mesh.elements if element.kind == kind)


def write_csv(rows: list[dict[str, int | float | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(rows: list[dict[str, int | float | str]], path: Path, input_path: str) -> None:
    path.write_text(format_report(rows, input_path), encoding="utf-8")


def print_report(rows: list[dict[str, int | float | str]], input_path: str) -> None:
    print(format_report(rows, input_path))


def format_report(rows: list[dict[str, int | float | str]], input_path: str) -> str:
    solve_rows = [row for row in rows if row["source"] == "solve_level"]
    visual_rows = [row for row in rows if row["source"] == "mesh_level"]
    solve_pass = all(row_passes(row) for row in solve_rows)
    visual_pass = all(row_passes(row) for row in visual_rows)
    lines = [
        f"input = {input_path}",
        f"solve_status = {'PASS' if solve_pass else 'CHECK'}",
        f"mesh_figure_status = {'PASS' if visual_pass else 'VISUAL_WARNINGS'}",
        "",
        "source, level, mesh, N, h, nodes, elems, Q4, C5, AS6, over, hanging, unknown",
    ]
    for row in rows:
        lines.append(
            "{source}, {level}, {mesh}, {N}, {target_h:.8g}, {nodes}, {elements}, "
            "{q4_elements}, {c5_elements}, {as6_elements}, {over_connected_edges}, "
            "{hanging_edges}, {unknown_element_kinds}".format(**row)
        )
    return "\n".join(lines) + "\n"


def row_passes(row: dict[str, int | float | str]) -> bool:
    return (
        int(row["over_connected_edges"]) == 0
        and int(row["hanging_edges"]) == 0
        and int(row["unknown_element_kinds"]) == 0
    )


if __name__ == "__main__":
    main()
