from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "inputs" / "strap_mesh_input.txt"


@dataclass(frozen=True)
class MeshLevel:
    label: str
    n: int
    target_h: float


@dataclass(frozen=True)
class StrapInput:
    topology_segments: int
    mesh_levels: tuple[MeshLevel, ...]
    solve_levels: tuple[MeshLevel, ...]


def load_strap_input(path: str | Path | None = None) -> StrapInput:
    input_path = Path(path) if path is not None else DEFAULT_INPUT
    data: dict[str, list[str]] = {}
    with input_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError(f"Invalid input line in {input_path}: {raw_line.rstrip()}")
            key, value = line.split("=", 1)
            data.setdefault(key.strip(), []).append(value.strip())

    topology_segments = int(_single(data, "topology_segments", "2"))
    mesh_levels = tuple(_parse_level(value) for value in data.get("mesh_level", []))
    solve_levels = tuple(_parse_level(value) for value in data.get("solve_level", []))
    if not mesh_levels:
        mesh_levels = (
            MeshLevel("very coarse visual", 2, 0.014),
            MeshLevel("N=4", 4, 0.01),
        )
    if not solve_levels:
        solve_levels = (
            MeshLevel("coarse", 4, 0.01),
            MeshLevel("medium", 6, 0.005),
            MeshLevel("reference", 9, 1.0 / 300.0),
        )
    return StrapInput(
        topology_segments=topology_segments,
        mesh_levels=mesh_levels,
        solve_levels=solve_levels,
    )


def _single(data: dict[str, list[str]], key: str, default: str) -> str:
    values = data.get(key)
    if not values:
        return default
    if len(values) > 1:
        raise ValueError(f"Expected one value for {key}, got {len(values)}")
    return values[0]


def _parse_level(value: str) -> MeshLevel:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Level must be 'label, N, target_h', got: {value}")
    return MeshLevel(label=parts[0], n=int(parts[1]), target_h=float(parts[2]))
