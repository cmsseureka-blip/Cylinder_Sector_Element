from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from draw_strap_q4_only_gmsh_mesh import build_gmsh_q4_mesh, draw_mesh

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    levels = [
        ("about 100 Q4", 1.0),
        ("about 150 Q4", 1.25),
        ("about 200 Q4", 2.5),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2), constrained_layout=True)
    rows = []
    for ax, (label, n) in zip(axes, levels):
        nodes, quads, other_count = build_gmsh_q4_mesh(n, force_all_quads=False)
        draw_mesh(ax, nodes, quads, n, label, other_count)
        rows.append((label, n, len(nodes), len(quads), other_count))
    stem = OUT / "strap_q4_only_coarse_100_200_candidates"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    lines = ["label,N,nodes,q4_elements,other_elements"]
    for row in rows:
        lines.append(",".join(str(value) for value in row))
    stem.with_suffix(".csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
