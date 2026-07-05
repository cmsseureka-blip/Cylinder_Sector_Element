from __future__ import annotations

import argparse
import collections
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECK = ROOT / "inputs" / "strap_n2_node_connectivity_input.txt"
OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"


EDGE_PAIRS = {
    "Q4": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "AS6": ((0, 1), (1, 3), (3, 5), (5, 4), (4, 2), (2, 0)),
    "C4": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "C5": ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0)),
    "C6": ((0, 1), (1, 2), (2, 5), (5, 4), (4, 3), (3, 0)),
}

POLYGON_ORDER = {
    "AS6": (0, 1, 3, 5, 4, 2),
}


@dataclass
class MeshBlock:
    name: str
    meta: dict[str, str]
    nodes: dict[int, tuple[float, float]]
    elements: list[tuple[int, str, tuple[int, ...]]]


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = parse_deck(Path(args.input))
    rows = [audit_block(block) for block in blocks]

    report_path = OUT / "strap_n2_input_check_report.txt"
    csv_path = OUT / "strap_n2_input_check_report.csv"
    figure_stem = OUT / "strap_n2_input_check_zoom"
    report_path.write_text(format_report(rows, args.input), encoding="utf-8")
    write_csv(rows, csv_path)
    draw_zoom_figure(blocks, figure_stem)

    print(format_report(rows, args.input))
    print(report_path)
    print(csv_path)
    print(figure_stem.with_suffix(".png"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check an exported node/connectivity deck and draw labeled zooms.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_DECK),
        help="Path to exported node/connectivity txt deck.",
    )
    return parser.parse_args()


def parse_deck(path: Path) -> list[MeshBlock]:
    blocks: list[MeshBlock] = []
    current_name = "unnamed"
    meta: dict[str, str] = {}
    nodes: dict[int, tuple[float, float]] = {}
    elements: list[tuple[int, str, tuple[int, ...]]] = []
    section = ""

    def flush() -> None:
        nonlocal current_name, meta, nodes, elements
        if nodes or elements:
            blocks.append(MeshBlock(current_name, dict(meta), dict(nodes), list(elements)))
        current_name = "unnamed"
        meta = {}
        nodes = {}
        elements = []

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("# mesh ="):
                flush()
                current_name = line.split("=", 1)[1].strip()
                continue
            if line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip()
                continue
            if section == "meta" and "=" in line:
                key, value = line.split("=", 1)
                meta[key.strip()] = value.strip()
            elif section == "nodes":
                parts = [part.strip() for part in line.split(",")]
                if len(parts) != 3:
                    raise ValueError(f"Invalid node line: {line}")
                nodes[int(parts[0])] = (float(parts[1]), float(parts[2]))
            elif section == "elements":
                parts = [part.strip() for part in line.split(",", 2)]
                if len(parts) != 3:
                    raise ValueError(f"Invalid element line: {line}")
                conn = tuple(int(item) for item in parts[2].split())
                elements.append((int(parts[0]), parts[1], conn))
    flush()
    return blocks


def audit_block(block: MeshBlock) -> dict[str, int | str]:
    node_ids = set(block.nodes)
    referenced = [node for _, _, conn in block.elements for node in conn]
    missing_refs = sum(1 for node in referenced if node not in node_ids)
    duplicate_node_ids = len(block.nodes) - len(node_ids)
    unused_nodes = len(node_ids - set(referenced))
    duplicate_coordinates = count_duplicate_coordinates(block)
    meta_node_mismatch = int(meta_int(block, "node_count") not in (None, len(block.nodes)))
    meta_element_mismatch = int(meta_int(block, "element_count") not in (None, len(block.elements)))
    meta_kind_mismatch = count_meta_kind_mismatches(block)
    repeated_nodes_in_elements = sum(1 for _, _, conn in block.elements if len(set(conn)) != len(conn))
    unknown_kinds = sum(1 for _, kind, _ in block.elements if kind not in EDGE_PAIRS)
    wrong_arity = sum(1 for _, kind, conn in block.elements if kind in EDGE_PAIRS and max(max(pair) for pair in EDGE_PAIRS[kind]) >= len(conn))
    edge_count = count_edges(block)
    over_connected = sum(1 for count in edge_count.values() if count > 2)
    free_edges = sum(1 for count in edge_count.values() if count == 1)
    hanging_edges = count_hanging_nodes(block, list(edge_count.keys()))
    return {
        "mesh": block.name,
        "nodes": len(block.nodes),
        "elements": len(block.elements),
        "missing_node_refs": missing_refs,
        "duplicate_node_ids": duplicate_node_ids,
        "unused_nodes": unused_nodes,
        "duplicate_coordinates": duplicate_coordinates,
        "meta_node_mismatch": meta_node_mismatch,
        "meta_element_mismatch": meta_element_mismatch,
        "meta_kind_mismatch": meta_kind_mismatch,
        "repeated_nodes_in_elements": repeated_nodes_in_elements,
        "unknown_kinds": unknown_kinds,
        "wrong_arity": wrong_arity,
        "over_connected_edges": over_connected,
        "free_edges": free_edges,
        "hanging_edges": hanging_edges,
        "status": "PASS" if missing_refs == 0 and duplicate_node_ids == 0 and unused_nodes == 0 and duplicate_coordinates == 0 and meta_node_mismatch == 0 and meta_element_mismatch == 0 and meta_kind_mismatch == 0 and repeated_nodes_in_elements == 0 and unknown_kinds == 0 and wrong_arity == 0 and over_connected == 0 and hanging_edges == 0 else "CHECK",
    }


def count_duplicate_coordinates(block: MeshBlock) -> int:
    rounded = [(round(x, 10), round(y, 10)) for x, y in block.nodes.values()]
    return len(rounded) - len(set(rounded))


def meta_int(block: MeshBlock, key: str) -> int | None:
    value = block.meta.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def count_meta_kind_mismatches(block: MeshBlock) -> int:
    actual: collections.Counter[str] = collections.Counter(kind for _, kind, _ in block.elements)
    mismatches = 0
    for kind, count in actual.items():
        expected = meta_int(block, f"{kind}_elements")
        if expected is not None and expected != count:
            mismatches += 1
    return mismatches


def count_edges(block: MeshBlock) -> collections.Counter[tuple[int, int]]:
    edge_count: collections.Counter[tuple[int, int]] = collections.Counter()
    for _, kind, conn in block.elements:
        pairs = EDGE_PAIRS.get(kind, tuple((i, (i + 1) % len(conn)) for i in range(len(conn))))
        for a, b in pairs:
            edge_count[tuple(sorted((conn[a], conn[b])))] += 1
    return edge_count


def count_hanging_nodes(block: MeshBlock, edges: list[tuple[int, int]]) -> int:
    ids = sorted(block.nodes)
    coords = {node_id: np.asarray(block.nodes[node_id], dtype=float) for node_id in ids}
    hanging = 0
    for a_id, b_id in edges:
        a = coords[a_id]
        b = coords[b_id]
        segment = b - a
        length2 = float(np.dot(segment, segment))
        if length2 <= 1.0e-24:
            continue
        lo = np.minimum(a, b) - 1.0e-8
        hi = np.maximum(a, b) + 1.0e-8
        length = length2**0.5
        for node_id, point in coords.items():
            if node_id in (a_id, b_id):
                continue
            if not (lo[0] <= point[0] <= hi[0] and lo[1] <= point[1] <= hi[1]):
                continue
            cross = abs(float(segment[0] * (point[1] - a[1]) - segment[1] * (point[0] - a[0]))) / length
            dot = float(np.dot(point - a, segment))
            if cross <= 1.0e-8 and 1.0e-8 < dot < length2 - 1.0e-8:
                hanging += 1
                break
    return hanging


def format_report(rows: list[dict[str, int | str]], input_path: str) -> str:
    overall = "PASS" if all(row["status"] == "PASS" for row in rows) else "CHECK"
    lines = [
        f"input = {input_path}",
        f"overall_status = {overall}",
        "",
        "mesh, status, nodes, elements, missing_refs, unused_nodes, duplicate_coordinates, meta_node_mismatch, meta_element_mismatch, meta_kind_mismatch, repeated_element_nodes, unknown, wrong_arity, over, free, hanging",
    ]
    for row in rows:
        lines.append(
            "{mesh}, {status}, {nodes}, {elements}, {missing_node_refs}, "
            "{unused_nodes}, {duplicate_coordinates}, {meta_node_mismatch}, "
            "{meta_element_mismatch}, {meta_kind_mismatch}, "
            "{repeated_nodes_in_elements}, {unknown_kinds}, {wrong_arity}, "
            "{over_connected_edges}, {free_edges}, {hanging_edges}".format(**row)
        )
    return "\n".join(lines) + "\n"


def write_csv(rows: list[dict[str, int | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def draw_zoom_figure(blocks: list[MeshBlock], stem: Path) -> None:
    fig, axes = plt.subplots(len(blocks), 1, figsize=(6.0, 3.6 * len(blocks)), constrained_layout=True)
    if len(blocks) == 1:
        axes = [axes]
    for ax, block in zip(axes, blocks):
        draw_block(ax, block)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_block(ax, block: MeshBlock) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{block.name}: right-hole zoom with node and element IDs", fontsize=9)
    for element_id, kind, conn in block.elements:
        order = POLYGON_ORDER.get(kind, tuple(range(len(conn))))
        points = np.asarray([block.nodes[conn[index]] for index in order], dtype=float)
        centroid = points.mean(axis=0)
        if not in_right_hole_zoom(centroid):
            continue
        face, edge = style(kind)
        ax.add_patch(Polygon(points, closed=True, facecolor=face, edgecolor=edge, linewidth=0.5))
        ax.text(float(centroid[0]), float(centroid[1]), str(element_id), ha="center", va="center", fontsize=4.5, color="#222222")
    for node_id, point in block.nodes.items():
        p = np.asarray(point, dtype=float)
        if not in_right_hole_zoom(p):
            continue
        ax.plot(float(p[0]), float(p[1]), "o", ms=1.8, color="black")
        ax.text(float(p[0]), float(p[1]), str(node_id), fontsize=4.4, color="#111111", ha="left", va="bottom")
    ax.set_xlim(0.155, 0.232)
    ax.set_ylim(-0.008, 0.068)


def in_right_hole_zoom(point: np.ndarray) -> bool:
    return 0.155 <= float(point[0]) <= 0.232 and -0.008 <= float(point[1]) <= 0.068


def style(kind: str) -> tuple[str, str]:
    if kind == "Q4":
        return "#ffffff", "#777777"
    if kind == "AS6":
        return "#ffd8bd", "#c2410c"
    if kind == "C5":
        return "#d9ecff", "#2b6cb0"
    return "#f4f4f5", "#6b7280"


if __name__ == "__main__":
    main()
