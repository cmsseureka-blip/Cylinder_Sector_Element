from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    output = ROOT / "output"
    displacement_rows = read_csv(output / "lame_dof_convergence.csv")
    stress_rows = read_csv(output / "lame_stress_convergence.csv")
    save_plot(displacement_rows, stress_rows)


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
        number = float(value)
        converted[key] = int(number) if number.is_integer() else number
    return converted


def save_plot(
    displacement_rows: list[dict[str, float | str]],
    stress_rows: list[dict[str, float | str]],
) -> None:
    rows = merge_error_rows(displacement_rows, stress_rows)
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "lame_angular_refinement_trends.png"

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.15), constrained_layout=True)
    metrics = [
        ("relative_rms_error", r"$e_u$", "radial displacement"),
        ("sigma_theta_error", r"$e_\theta$", "hoop stress"),
        ("von_mises_error", r"$e_{vm}$", "von Mises stress"),
    ]
    for ax, (key, ylabel, title) in zip(axes, metrics):
        plot_metric(ax, rows, key, ylabel, title)

    fig.savefig(out_path, dpi=180)
    print(f"saved: {out_path}")


def merge_error_rows(
    displacement_rows: list[dict[str, float | str]],
    stress_rows: list[dict[str, float | str]],
) -> list[dict[str, float | str]]:
    stress_by_case = {
        (row["element"], row["angular_divisions"]): row
        for row in stress_rows
    }
    rows: list[dict[str, float | str]] = []
    for displacement in displacement_rows:
        angular_divisions = int(displacement["angular_divisions"])
        stress = stress_by_case[(displacement["element"], angular_divisions)]
        rows.append(
            {
                "element": displacement["element"],
                "angular_divisions": angular_divisions,
                "h_theta": 1.0 / angular_divisions,
                "relative_rms_error": displacement["relative_rms_error"],
                "sigma_theta_error": stress["sigma_theta_error"],
                "von_mises_error": stress["von_mises_error"],
            }
        )
    return rows


def plot_metric(
    ax,
    rows: list[dict[str, float | str]],
    key: str,
    ylabel: str,
    title: str,
) -> None:
    styles = {
        "curved_sector": {
            "marker": "o",
            "label": "proposed",
            "color": "#1f77b4",
        },
        "H8": {
            "marker": "s",
            "label": "H8",
            "color": "#d62728",
        },
        "H20": {
            "marker": "^",
            "label": "H20",
            "color": "#2ca02c",
        },
    }
    for element, style in styles.items():
        data = [row for row in rows if row["element"] == element]
        data.sort(key=lambda row: float(row["h_theta"]))
        ax.plot(
            [row["h_theta"] for row in data],
            [row[key] for row in data],
            linewidth=2.0,
            **style,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"circumferential mesh size $h_\theta = 1/N_\theta$")
    ax.set_ylabel(f"relative error {ylabel}")
    ax.set_title(title)
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax.legend(fontsize=8)


if __name__ == "__main__":
    main()
