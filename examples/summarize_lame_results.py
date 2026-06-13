from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"


def main() -> None:
    displacement_rows = read_csv(OUTPUT / "lame_dof_convergence.csv")
    stress_rows = read_csv(OUTPUT / "lame_stress_convergence.csv")
    summary_rows = build_summary(displacement_rows, stress_rows)

    write_csv(summary_rows, OUTPUT / "lame_summary_table.csv")
    write_markdown(summary_rows, OUTPUT / "lame_summary_table.md")
    write_latex(summary_rows, OUTPUT / "lame_summary_table.tex")
    print_table(summary_rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run convergence_lame_dof.py and convergence_lame_stress.py first."
        )
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_summary(
    displacement_rows: list[dict[str, str]],
    stress_rows: list[dict[str, str]],
) -> list[dict[str, float]]:
    disp = index_by_case(displacement_rows)
    stress = index_by_case(stress_rows)
    angular_cases = sorted({case[0] for case in disp})

    rows = []
    for angular_divisions in angular_cases:
        curved_disp = disp[(angular_divisions, "curved_sector")]
        h8_disp = disp[(angular_divisions, "H8")]
        h20_disp = disp.get((angular_divisions, "H20"))
        curved_stress = stress[(angular_divisions, "curved_sector")]
        h8_stress = stress[(angular_divisions, "H8")]
        h20_stress = stress.get((angular_divisions, "H20"))

        row = {
            "angular_divisions": angular_divisions,
            "curved_dof": int(curved_disp["dof"]),
            "h8_dof": int(h8_disp["dof"]),
            "h20_dof": int(h20_disp["dof"]) if h20_disp else "",
            "curved_disp_error": float(curved_disp["relative_rms_error"]),
            "h8_disp_error": float(h8_disp["relative_rms_error"]),
            "h20_disp_error": float(h20_disp["relative_rms_error"]) if h20_disp else "",
            "disp_error_ratio_h8_over_curved": ratio(
                h8_disp["relative_rms_error"], curved_disp["relative_rms_error"]
            ),
            "curved_hoop_error": float(curved_stress["sigma_theta_error"]),
            "h8_hoop_error": float(h8_stress["sigma_theta_error"]),
            "h20_hoop_error": float(h20_stress["sigma_theta_error"]) if h20_stress else "",
            "hoop_error_ratio_h8_over_curved": ratio(
                h8_stress["sigma_theta_error"], curved_stress["sigma_theta_error"]
            ),
            "curved_vm_error": float(curved_stress["von_mises_error"]),
            "h8_vm_error": float(h8_stress["von_mises_error"]),
            "h20_vm_error": float(h20_stress["von_mises_error"]) if h20_stress else "",
            "vm_error_ratio_h8_over_curved": ratio(
                h8_stress["von_mises_error"], curved_stress["von_mises_error"]
            ),
        }
        rows.append(row)
    return rows


def index_by_case(rows: list[dict[str, str]]) -> dict[tuple[int, str], dict[str, str]]:
    return {
        (int(row["angular_divisions"]), row["element"]): row
        for row in rows
    }


def ratio(numerator: str, denominator: str) -> float:
    return float(numerator) / float(denominator)


def write_csv(rows: list[dict[str, float]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {path}")


def write_markdown(rows: list[dict[str, float]], path: Path) -> None:
    headers = [
        "Ang. div.",
        "DOF c/H8/H20",
        "Disp. c/H8/H20",
        "Hoop c/H8/H20",
        "VM c/H8/H20",
        "H8/c ratios disp/hoop/VM",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["angular_divisions"]),
                    triple(row["curved_dof"], row["h8_dof"], row["h20_dof"], integer=True),
                    triple(row["curved_disp_error"], row["h8_disp_error"], row["h20_disp_error"]),
                    triple(row["curved_hoop_error"], row["h8_hoop_error"], row["h20_hoop_error"]),
                    triple(row["curved_vm_error"], row["h8_vm_error"], row["h20_vm_error"]),
                    (
                        f"{row['disp_error_ratio_h8_over_curved']:.2f}/"
                        f"{row['hoop_error_ratio_h8_over_curved']:.2f}/"
                        f"{row['vm_error_ratio_h8_over_curved']:.2f}x"
                    ),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved: {path}")


def write_latex(rows: list[dict[str, float]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{rlllll}",
        r"\hline",
        (
            r"Ang. div. & DOF (c/H8/H20) & $e_u$ (c/H8/H20) & "
            r"$e_{\theta}$ (c/H8/H20) & $e_{vm}$ (c/H8/H20) & "
            r"H8/c ratios \\"
        ),
        r"\hline",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(row["angular_divisions"]),
                    triple(row["curved_dof"], row["h8_dof"], row["h20_dof"], integer=True),
                    triple(row["curved_disp_error"], row["h8_disp_error"], row["h20_disp_error"]),
                    triple(row["curved_hoop_error"], row["h8_hoop_error"], row["h20_hoop_error"]),
                    triple(row["curved_vm_error"], row["h8_vm_error"], row["h20_vm_error"]),
                    (
                        f"{row['disp_error_ratio_h8_over_curved']:.2f}/"
                        f"{row['hoop_error_ratio_h8_over_curved']:.2f}/"
                        f"{row['vm_error_ratio_h8_over_curved']:.2f}"
                    ),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {path}")


def print_table(rows: list[dict[str, float]]) -> None:
    print("Lame summary table")
    print("ang div  DOF c/H8/H20   disp c/H8/H20")
    for row in rows:
        print(
            f"{row['angular_divisions']:>7d}  "
            f"{triple(row['curved_dof'], row['h8_dof'], row['h20_dof'], integer=True):>14}  "
            f"{triple(row['curved_disp_error'], row['h8_disp_error'], row['h20_disp_error'])}"
        )


def sci(value: float) -> str:
    return f"{value:.3e}"


def triple(a: float, b: float, c, integer: bool = False) -> str:
    if integer:
        return f"{a}/{b}/{c}" if c != "" else f"{a}/{b}/-"
    return f"{sci(a)}/{sci(b)}/{sci(c)}" if c != "" else f"{sci(a)}/{sci(b)}/-"


if __name__ == "__main__":
    main()
