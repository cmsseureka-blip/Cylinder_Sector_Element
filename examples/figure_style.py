from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator


ELEMENT_ORDER = ("proposed8", "trig12", "H8", "H20")
ELEMENT_STYLES = {
    "proposed8": {
        "color": "#666666",
        "marker": "o",
        "label": "proposed8",
        "linestyle": "-",
    },
    "trig12": {
        "color": "#1f77b4",
        "marker": "D",
        "label": "trig12",
        "linestyle": "-",
    },
    "H8": {
        "color": "#ff7f0e",
        "marker": "s",
        "label": "H8",
        "linestyle": "-",
    },
    "H20": {
        "color": "#d62728",
        "marker": "^",
        "label": "H20",
        "linestyle": "-",
    },
}


def apply_journal_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 0.8,
            "lines.linewidth": 2.2,
            "lines.markersize": 6.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
        }
    )


def save_figure(fig: mpl.figure.Figure, path_without_suffix: Path) -> None:
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    png_path = path_without_suffix.with_suffix(".png")
    pdf_path = path_without_suffix.with_suffix(".pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {png_path}")
    print(f"saved: {pdf_path}")


def format_log_axes(ax: mpl.axes.Axes) -> None:
    ax.xaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.grid(True, which="major", linewidth=0.45, color="0.82")
    ax.grid(True, which="minor", linewidth=0.25, color="0.90", alpha=0.55)
    ax.tick_params(direction="out", length=3.5, width=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def clean_axes(ax: mpl.axes.Axes, grid: bool = False) -> None:
    if grid:
        ax.grid(True, which="major", linewidth=0.45, color="0.84")
    else:
        ax.grid(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
