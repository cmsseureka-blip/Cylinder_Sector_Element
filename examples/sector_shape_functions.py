from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import SectorGeometry, sector_shape_functions  # noqa: E402


def main() -> None:
    center = np.array([0.0, 0.0])
    arc_start = np.array([1.0, 0.0])
    arc_end = np.array([np.cos(np.deg2rad(70.0)), np.sin(np.deg2rad(70.0))])
    geometry = SectorGeometry.from_nodes(center, arc_start, arc_end)

    rho = np.linspace(0.0, 1.0, 120)
    eta = np.linspace(0.0, 1.0, 120)
    Rho, Eta = np.meshgrid(rho, eta)
    N = sector_shape_functions(Rho, Eta)

    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "sector_shape_functions.png"

    fig = plt.figure(figsize=(12.0, 4.4), constrained_layout=True)
    titles = ("N1 center", "N2 arc start", "N3 arc end")
    for i, title in enumerate(titles):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.plot_surface(Rho, Eta, N[..., i], cmap="viridis", linewidth=0, antialiased=True)
        ax.set_title(title)
        ax.set_xlabel("rho")
        ax.set_ylabel("eta")
        ax.set_zlabel(f"N{i + 1}")
        ax.set_zlim(0.0, 1.0)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
