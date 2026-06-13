from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_element import cylindrical_sector_solid_mesh, sector_mesh  # noqa: E402


def main() -> None:
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "center_sector_mesh_demo.png"

    mesh2d = sector_mesh(
        radius=1.0,
        angular_divisions=16,
        theta_start=0.0,
        theta_end=1.5 * 3.141592653589793,
    )
    mesh3d = cylindrical_sector_solid_mesh(
        radius=1.0,
        height=0.7,
        angular_divisions=16,
        axial_divisions=3,
        theta_start=0.0,
        theta_end=1.5 * 3.141592653589793,
    )

    fig = plt.figure(figsize=(10.5, 4.8), constrained_layout=True)
    ax2 = fig.add_subplot(1, 2, 1)
    ax3 = fig.add_subplot(1, 2, 2, projection="3d")

    draw_2d_mesh(ax2, mesh2d)
    draw_3d_mesh(ax3, mesh3d)

    fig.suptitle("Center-filled sector meshes")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"saved: {out_path}")


def draw_2d_mesh(ax, mesh) -> None:
    for conn in mesh.elements:
        xy = mesh.nodes[list(conn) + [conn[0]]]
        ax.plot(xy[:, 0], xy[:, 1], color="#111827", linewidth=0.8)
    ax.scatter(mesh.nodes[:, 0], mesh.nodes[:, 1], s=18, color="#2563eb", zorder=3)
    ax.set_aspect("equal")
    ax.set_title("2D 3-node sector mesh")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, linewidth=0.4, alpha=0.25)


def draw_3d_mesh(ax, mesh) -> None:
    faces = []
    for conn in mesh.elements:
        nodes = mesh.nodes[conn]
        faces.extend(
            [
                nodes[[0, 1, 2]],
                nodes[[3, 5, 4]],
                nodes[[1, 4, 5, 2]],
                nodes[[0, 3, 4, 1]],
                nodes[[0, 2, 5, 3]],
            ]
        )
    collection = Poly3DCollection(
        faces,
        facecolor="#93c5fd",
        edgecolor="#1f2937",
        linewidth=0.35,
        alpha=0.72,
    )
    ax.add_collection3d(collection)
    ax.scatter(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.nodes[:, 2], s=8, color="#1d4ed8")
    mins = mesh.nodes.min(axis=0)
    maxs = mesh.nodes.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = max(maxs - mins)
    ax.set_xlim(center[0] - 0.55 * span, center[0] + 0.55 * span)
    ax.set_ylim(center[1] - 0.55 * span, center[1] + 0.55 * span)
    ax.set_zlim(center[2] - 0.55 * span, center[2] + 0.55 * span)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title("3D 6-node cylinder sector mesh")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=24, azim=-52)


if __name__ == "__main__":
    main()
