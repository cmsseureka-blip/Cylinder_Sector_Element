from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from draw_strap_swept_q4_vs_hybrid_mesh import audit_q4_mesh, build_swept_q4_mesh  # noqa: E402
from run_strap_uniform_q4_cutcell_study import MODES, build_uniform_q4_cutcell_strap  # noqa: E402
from strap_input import DEFAULT_INPUT, MeshLevel, load_strap_input  # noqa: E402

INPUT_OUT = ROOT / "inputs"
DATA_OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"


def main() -> None:
    args = parse_args()
    config = load_strap_input(args.input)
    level = find_n2_level(config.mesh_levels)
    INPUT_OUT.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)

    swept = build_swept_q4_mesh(level.n, target_h=level.target_h)
    hybrid = build_uniform_q4_cutcell_strap(level.n, mode=MODES[1], target_h=level.target_h)

    swept_txt = INPUT_OUT / "strap_n2_swept_q4_node_connectivity.txt"
    hybrid_txt = INPUT_OUT / "strap_n2_hybrid_as6_c5_node_connectivity.txt"
    combined_txt = INPUT_OUT / "strap_n2_node_connectivity_input.txt"

    swept_block = format_visual_q4_deck(
        mesh_name="swept_q4_chordal",
        level=level,
        nodes=swept.nodes,
        elements=[("Q4", conn) for conn in swept.elements],
        audit=audit_q4_mesh(swept),
    )
    hybrid_block = format_solver_deck(
        mesh_name="hybrid_as6_c5",
        level=level,
        nodes=hybrid.nodes,
        elements=[(element.kind, element.conn) for element in hybrid.elements],
    )

    swept_txt.write_text(swept_block, encoding="utf-8")
    hybrid_txt.write_text(hybrid_block, encoding="utf-8")
    combined_txt.write_text(swept_block + "\n\n" + hybrid_block, encoding="utf-8")

    write_node_csv(DATA_OUT / "strap_n2_swept_q4_nodes.csv", swept.nodes)
    write_element_csv(DATA_OUT / "strap_n2_swept_q4_elements.csv", [("Q4", conn) for conn in swept.elements])
    write_node_csv(DATA_OUT / "strap_n2_hybrid_as6_c5_nodes.csv", hybrid.nodes)
    write_element_csv(
        DATA_OUT / "strap_n2_hybrid_as6_c5_elements.csv",
        [(element.kind, element.conn) for element in hybrid.elements],
    )

    print(combined_txt)
    print(swept_txt)
    print(hybrid_txt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export current N=2 strap mesh node coordinates and connectivity.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to the strap mesh text input file.",
    )
    return parser.parse_args()


def find_n2_level(levels: tuple[MeshLevel, ...]) -> MeshLevel:
    for level in levels:
        if level.n == 2:
            return level
    raise ValueError("No mesh_level with N=2 was found in the input file.")


def format_visual_q4_deck(
    *,
    mesh_name: str,
    level: MeshLevel,
    nodes: list[tuple[float, float]],
    elements: list[tuple[str, tuple[int, ...]]],
    audit: dict[str, int],
) -> str:
    return format_deck(
        mesh_name=mesh_name,
        level=level,
        nodes=nodes,
        elements=elements,
        extra_meta={
            "over_connected_edges": audit["over_connected_edges"],
            "hanging_edges": audit["hanging_edges"],
        },
    )


def format_solver_deck(
    *,
    mesh_name: str,
    level: MeshLevel,
    nodes,
    elements: list[tuple[str, tuple[int, ...]]],
) -> str:
    counts: dict[str, int] = {}
    for kind, _ in elements:
        counts[kind] = counts.get(kind, 0) + 1
    return format_deck(
        mesh_name=mesh_name,
        level=level,
        nodes=[(float(x), float(y)) for x, y in nodes],
        elements=elements,
        extra_meta={f"{kind}_elements": count for kind, count in sorted(counts.items())},
    )


def format_deck(
    *,
    mesh_name: str,
    level: MeshLevel,
    nodes: list[tuple[float, float]],
    elements: list[tuple[str, tuple[int, ...]]],
    extra_meta: dict[str, int],
) -> str:
    lines = [
        f"# mesh = {mesh_name}",
        "# node_id and element connectivity are 1-based.",
        "# coordinates are in the current strap-plate model units.",
        "[meta]",
        f"level = {level.label}",
        f"N = {level.n}",
        f"target_h = {level.target_h:.16g}",
        f"node_count = {len(nodes)}",
        f"element_count = {len(elements)}",
    ]
    for key, value in extra_meta.items():
        lines.append(f"{key} = {value}")
    lines.extend(
        [
            "",
            "[nodes]",
            "# node_id, x, y",
        ]
    )
    for index, (x, y) in enumerate(nodes, start=1):
        lines.append(f"{index}, {x:.12g}, {y:.12g}")
    lines.extend(
        [
            "",
            "[elements]",
            "# element_id, kind, node_ids",
        ]
    )
    for index, (kind, conn) in enumerate(elements, start=1):
        node_ids = " ".join(str(int(node) + 1) for node in conn)
        lines.append(f"{index}, {kind}, {node_ids}")
    return "\n".join(lines) + "\n"


def write_node_csv(path: Path, nodes) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["node_id", "x", "y"])
        for index, (x, y) in enumerate(nodes, start=1):
            writer.writerow([index, float(x), float(y)])


def write_element_csv(path: Path, elements: list[tuple[str, tuple[int, ...]]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["element_id", "kind", "node_ids_1_based"])
        for index, (kind, conn) in enumerate(elements, start=1):
            writer.writerow([index, kind, " ".join(str(int(node) + 1) for node in conn)])


if __name__ == "__main__":
    main()
