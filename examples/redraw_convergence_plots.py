from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from convergence_lame_dof import save_plot as save_dof_plot  # noqa: E402
from convergence_lame_h_rate import save_plot as save_h_rate_plot  # noqa: E402
from convergence_lame_radial import save_plot as save_radial_plot  # noqa: E402
from convergence_lame_stress import save_plot as save_stress_plot  # noqa: E402
from geometry_exactness_study import save_plot as save_geometry_plot  # noqa: E402
from thickness_ratio_lame_study import save_plot as save_thickness_plot  # noqa: E402


def main() -> None:
    output = ROOT / "output"
    redraw("geometry exactness", output / "geometry_exactness_study.csv", save_geometry_plot)
    redraw("DOF convergence", output / "lame_dof_convergence.csv", save_dof_plot)
    redraw("stress convergence", output / "lame_stress_convergence.csv", save_stress_plot)
    save_h_rate_plot(
        read_csv(output / "lame_dof_convergence.csv"),
        read_csv(output / "lame_stress_convergence.csv"),
    )
    print("redrew angular-refinement trends from lame_dof_convergence.csv and lame_stress_convergence.csv")
    redraw("radial convergence", output / "lame_radial_convergence.csv", save_radial_plot)
    redraw("thickness-ratio study", output / "lame_thickness_ratio_study.csv", save_thickness_plot)


def redraw(label: str, path: Path, save_plot) -> None:
    rows = read_csv(path)
    save_plot(rows)
    print(f"redrew {label} from {path.name}")


def read_csv(path: Path) -> list[dict[str, float | str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run the corresponding study first.")
    with path.open(newline="", encoding="utf-8") as f:
        return [convert_row(row) for row in csv.DictReader(f)]


def convert_row(row: dict[str, str]) -> dict[str, float | str]:
    converted: dict[str, float | str] = {}
    for key, value in row.items():
        if key == "element":
            converted[key] = value
            continue
        try:
            number = float(value)
        except ValueError:
            converted[key] = value
            continue
        converted[key] = int(number) if number.is_integer() else number
    return converted


if __name__ == "__main__":
    main()
