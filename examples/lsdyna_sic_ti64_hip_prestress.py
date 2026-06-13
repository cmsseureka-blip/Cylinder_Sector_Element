from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BoxEncapsulation:
    """Rectangular SiC core fully encapsulated by a uniform Ti shell."""

    core_x_mm: float = 100.0
    core_y_mm: float = 100.0
    core_z_mm: float = 25.0
    shell_thickness_mm: float = 4.0

    @property
    def outer_x_mm(self) -> float:
        return self.core_x_mm + 2.0 * self.shell_thickness_mm

    @property
    def outer_y_mm(self) -> float:
        return self.core_y_mm + 2.0 * self.shell_thickness_mm

    @property
    def outer_z_mm(self) -> float:
        return self.core_z_mm + 2.0 * self.shell_thickness_mm

    def core_area_normal_to(self, axis: str) -> float:
        if axis == "x":
            return self.core_y_mm * self.core_z_mm
        if axis == "y":
            return self.core_x_mm * self.core_z_mm
        if axis == "z":
            return self.core_x_mm * self.core_y_mm
        raise ValueError(f"unknown axis: {axis}")

    def metal_area_normal_to(self, axis: str) -> float:
        if axis == "x":
            outer = self.outer_y_mm * self.outer_z_mm
        elif axis == "y":
            outer = self.outer_x_mm * self.outer_z_mm
        elif axis == "z":
            outer = self.outer_x_mm * self.outer_y_mm
        else:
            raise ValueError(f"unknown axis: {axis}")
        return outer - self.core_area_normal_to(axis)


@dataclass(frozen=True)
class ElasticMaterial:
    name: str
    pid: int
    mid: int
    density_tonne_per_mm3: float
    young_mpa: float
    poisson: float
    cte_per_c: float


@dataclass(frozen=True)
class HipProcess:
    stress_free_temp_c: float = 920.0
    room_temp_c: float = 25.0
    hip_pressure_mpa: float = 100.0
    end_time_ms: float = 1.0

    @property
    def cooling_delta_c(self) -> float:
        return self.room_temp_c - self.stress_free_temp_c

    @property
    def positive_cooling_drop_c(self) -> float:
        return self.stress_free_temp_c - self.room_temp_c


@dataclass(frozen=True)
class MeshSpec:
    core_divisions_x: int = 10
    core_divisions_y: int = 10
    core_divisions_z: int = 5
    shell_divisions: int = 2


@dataclass(frozen=True)
class StructuredMesh:
    nodes: list[tuple[float, float, float]]
    elements: list[tuple[int, int, tuple[int, int, int, int, int, int, int, int]]]
    anchor_nodes: dict[str, int]


SIC = ElasticMaterial(
    name="SiC elastic HIP proxy",
    pid=1,
    mid=1,
    density_tonne_per_mm3=3.16e-9,
    young_mpa=410_000.0,
    poisson=0.17,
    cte_per_c=4.3e-6,
)

TI64 = ElasticMaterial(
    name="Ti-6Al-4V elastic HIP proxy",
    pid=2,
    mid=2,
    density_tonne_per_mm3=4.43e-9,
    young_mpa=110_000.0,
    poisson=0.34,
    cte_per_c=9.0e-6,
)


def estimate_prestress(
    box: BoxEncapsulation,
    ceramic: ElasticMaterial,
    metal: ElasticMaterial,
    process: HipProcess,
) -> list[dict[str, float | str]]:
    """Return a force-balance estimate for residual normal stress.

    The estimate treats each principal direction as a two-material composite bar.
    It is useful for sizing the problem, not as a replacement for the LS-DYNA
    thermal-stress run.
    """

    thermal_mismatch = (metal.cte_per_c - ceramic.cte_per_c) * process.positive_cooling_drop_c
    rows: list[dict[str, float | str]] = []
    for axis in ("x", "y", "z"):
        ac = box.core_area_normal_to(axis)
        am = box.metal_area_normal_to(axis)
        stiffness = ceramic.young_mpa * metal.young_mpa * am
        stiffness /= ceramic.young_mpa * ac + metal.young_mpa * am
        ceramic_stress = -stiffness * thermal_mismatch
        metal_stress = -ceramic_stress * ac / am
        rows.append(
            {
                "axis": axis,
                "core_area_mm2": ac,
                "metal_area_mm2": am,
                "thermal_mismatch_strain": thermal_mismatch,
                "sic_stress_mpa": ceramic_stress,
                "ti64_stress_mpa": metal_stress,
            }
        )
    mean_sic = sum(float(row["sic_stress_mpa"]) for row in rows) / 3.0
    rows.append(
        {
            "axis": "mean",
            "core_area_mm2": 0.0,
            "metal_area_mm2": 0.0,
            "thermal_mismatch_strain": thermal_mismatch,
            "sic_stress_mpa": mean_sic,
            "ti64_stress_mpa": 0.0,
        }
    )
    return rows


def axis_points(core_length: float, shell_thickness: float, core_divisions: int, shell_divisions: int) -> list[float]:
    if core_divisions < 1:
        raise ValueError("core divisions must be positive")
    if shell_divisions < 1:
        raise ValueError("shell divisions must be positive")

    inner_min = -0.5 * core_length
    inner_max = 0.5 * core_length
    outer_min = inner_min - shell_thickness
    outer_max = inner_max + shell_thickness
    segments = (
        (outer_min, inner_min, shell_divisions),
        (inner_min, inner_max, core_divisions),
        (inner_max, outer_max, shell_divisions),
    )

    points: list[float] = []
    for start, stop, divisions in segments:
        for i in range(divisions + 1):
            value = start + (stop - start) * i / divisions
            if points and abs(value - points[-1]) < 1.0e-10:
                continue
            points.append(value)
    return points


def build_mesh(box: BoxEncapsulation, mesh_spec: MeshSpec) -> StructuredMesh:
    xs = axis_points(
        box.core_x_mm,
        box.shell_thickness_mm,
        mesh_spec.core_divisions_x,
        mesh_spec.shell_divisions,
    )
    ys = axis_points(
        box.core_y_mm,
        box.shell_thickness_mm,
        mesh_spec.core_divisions_y,
        mesh_spec.shell_divisions,
    )
    zs = axis_points(
        box.core_z_mm,
        box.shell_thickness_mm,
        mesh_spec.core_divisions_z,
        mesh_spec.shell_divisions,
    )

    nodes: list[tuple[float, float, float]] = []
    node_id: dict[tuple[int, int, int], int] = {}
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                node_id[(i, j, k)] = len(nodes) + 1
                nodes.append((x, y, z))

    elements: list[tuple[int, int, tuple[int, int, int, int, int, int, int, int]]] = []
    element_id = 1
    half_core = (0.5 * box.core_x_mm, 0.5 * box.core_y_mm, 0.5 * box.core_z_mm)
    for k in range(len(zs) - 1):
        for j in range(len(ys) - 1):
            for i in range(len(xs) - 1):
                centroid = (
                    0.5 * (xs[i] + xs[i + 1]),
                    0.5 * (ys[j] + ys[j + 1]),
                    0.5 * (zs[k] + zs[k + 1]),
                )
                in_core = (
                    abs(centroid[0]) < half_core[0]
                    and abs(centroid[1]) < half_core[1]
                    and abs(centroid[2]) < half_core[2]
                )
                pid = SIC.pid if in_core else TI64.pid
                conn = (
                    node_id[(i, j, k)],
                    node_id[(i + 1, j, k)],
                    node_id[(i + 1, j + 1, k)],
                    node_id[(i, j + 1, k)],
                    node_id[(i, j, k + 1)],
                    node_id[(i + 1, j, k + 1)],
                    node_id[(i + 1, j + 1, k + 1)],
                    node_id[(i, j + 1, k + 1)],
                )
                elements.append((element_id, pid, conn))
                element_id += 1

    anchors = {
        "xyz": node_id[(0, 0, 0)],
        "yz": node_id[(len(xs) - 1, 0, 0)],
        "z": node_id[(0, len(ys) - 1, 0)],
    }
    return StructuredMesh(nodes=nodes, elements=elements, anchor_nodes=anchors)


def fmt(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.9g}"
    return str(value)


def line(*values: object) -> str:
    return ",".join(fmt(value) for value in values)


def keyword_header(title: str) -> list[str]:
    return [
        "*KEYWORD",
        "*TITLE",
        title,
        "$ Units: mm, ms, tonne, N, MPa.",
        "$ Generated by examples/lsdyna_sic_ti64_hip_prestress.py",
    ]


def material_lines(materials: Iterable[ElasticMaterial], include_thermal: bool = True) -> list[str]:
    out = [
        "$",
        "$ ---------------- material and section definitions ----------------",
        "*SECTION_SOLID",
        "$ sid,elform",
        line(1, 1),
    ]
    for material in materials:
        out.extend(
            [
                "*PART",
                material.name,
                "$ pid,secid,mid,eosid,hgid,grav,adpopt,tmid",
                line(material.pid, 1, material.mid),
                "*MAT_ELASTIC",
                "$ mid,ro,e,pr,da,db,k",
                line(
                    material.mid,
                    material.density_tonne_per_mm3,
                    material.young_mpa,
                    material.poisson,
                    0.0,
                    0.0,
                    0.0,
                ),
            ]
        )

    if include_thermal:
        out.extend(
            [
                "*MAT_ADD_THERMAL_EXPANSION",
                "$ pid,lcid,mult,lcidy,multy,lcidz,multz",
            ]
        )
        for material in materials:
            out.append(line(material.pid, None, material.cte_per_c))
    return out


def mesh_lines(mesh: StructuredMesh) -> list[str]:
    out = [
        "$",
        "$ ---------------- conformal SiC/Ti64 target mesh ----------------",
        "*NODE",
        "$ nid,x,y,z",
    ]
    for nid, (x, y, z) in enumerate(mesh.nodes, start=1):
        out.append(line(nid, x, y, z))

    out.extend(["*ELEMENT_SOLID", "$ eid,pid,n1,n2,n3,n4,n5,n6,n7,n8"])
    for eid, pid, conn in mesh.elements:
        out.append(line(eid, pid, *conn))
    return out


def hip_control_lines(mesh: StructuredMesh, process: HipProcess) -> list[str]:
    return [
        "$",
        "$ ---------------- implicit thermal prestress step ----------------",
        "*CONTROL_SOLUTION",
        "$ soln",
        line(0),
        "*CONTROL_TIMESTEP",
        "$ dtinit,tssfac",
        line(None, 0.9),
        "*CONTROL_TERMINATION",
        "$ endtim",
        line(process.end_time_ms),
        "*CONTROL_ACCURACY",
        "$ osu,inn,pidosu,iacc",
        line(1, 4, None, 1),
        "*CONTROL_IMPLICIT_GENERAL",
        "$ imflag,dt0",
        line(1, 0.1 * process.end_time_ms),
        "*CONTROL_IMPLICIT_SOLUTION",
        "$ nsolvr,ilimit,maxref,dctol,ectol,rctol,lstol,abstol",
        line(12, None, None, 0.001, 0.01, None, None, 1.0e-20),
        "$ dnorm,diverg,istif,nlprint,nlnorm",
        line(0, 0, 0, 1, 4),
        "*DATABASE_BINARY_D3PLOT",
        line(process.end_time_ms / 10.0),
        "*DATABASE_GLSTAT",
        line(process.end_time_ms / 10.0),
        "*DATABASE_MATSUM",
        line(process.end_time_ms / 10.0),
        "*DATABASE_EXTENT_BINARY",
        "$ neiph,neips,maxint,strflg,sigflg,epsflg,rltflg,engflg",
        line(0, 0, 3, 1, 1, 1, 1, 1),
        "$",
        "$ The dynain file carries deformed geometry, stresses, and history data",
        "$ into a later explicit impact deck.",
        "*INTERFACE_SPRINGBACK_LSDYNA",
        "$",
        "$ Thermal curve is an increment from the stress-free HIP temperature",
        "$ to room temperature. Negative values produce cooling shrinkage.",
        "*LOAD_THERMAL_LOAD_CURVE",
        "$ lcid,lciddr",
        line(1),
        "*DEFINE_CURVE",
        "$ lcid,sidr,scla,sclo,offa,offo",
        line(1),
        "$ time,temperature_increment_C",
        line(0.0, 0.0),
        line(process.end_time_ms, process.cooling_delta_c),
        "$",
        "$ Minimal constraints remove rigid-body modes with low thermal bias.",
        "*BOUNDARY_SPC_NODE",
        "$ nid,cid,dofx,dofy,dofz,dofrx,dofry,dofrz",
        line(mesh.anchor_nodes["xyz"], 0, 1, 1, 1, 0, 0, 0),
        line(mesh.anchor_nodes["yz"], 0, 0, 1, 1, 0, 0, 0),
        line(mesh.anchor_nodes["z"], 0, 0, 0, 1, 0, 0, 0),
    ]


def ballistic_template_lines() -> list[str]:
    return [
        *keyword_header("SiC in Ti-6Al-4V ballistic template from HIP prestress"),
        "$",
        "$ Run hip_prestress.k first. It writes a dynain file. Then copy or point",
        "$ the *INCLUDE below to that dynain file for the explicit impact run.",
        "$",
        "$ Keep these elastic cards only as placeholders. For final impact work,",
        "$ replace SiC with *MAT_JOHNSON_HOLMQUIST_CERAMICS and Ti/projectile",
        "$ with the Johnson-Cook cards from your ballistic JC parameter deck.",
        *material_lines((SIC, TI64), include_thermal=False),
        "$",
        "$ Include HIP-prestressed target state here.",
        "$ If your dynain already contains nodes/elements, do not also include target_mesh.inc.",
        "*INCLUDE",
        "dynain",
        "$",
        "$ Add projectile mesh/material/initial velocity/contact here.",
        "$ Typical next cards to add from your JC workflow:",
        "$ *PART / *SECTION_SOLID / *MAT_JOHNSON_COOK for projectile",
        "$ *INITIAL_VELOCITY_GENERATION or *INITIAL_VELOCITY_NODE",
        "$ *CONTACT_ERODING_SURFACE_TO_SURFACE or an equivalent eroding contact",
        "$ *CONTROL_TERMINATION",
        "$ *DATABASE_BINARY_D3PLOT",
        "*END",
    ]


def hip_deck_lines(mesh: StructuredMesh, process: HipProcess) -> list[str]:
    return [
        *keyword_header("HIP cooling prestress: SiC core in Ti-6Al-4V capsule"),
        "$",
        "$ Stress-free state is assumed at HIP bonding temperature.",
        f"$ stress_free_temp_C = {process.stress_free_temp_c:.6g}",
        f"$ room_temp_C        = {process.room_temp_c:.6g}",
        f"$ cooling_delta_C    = {process.cooling_delta_c:.6g}",
        f"$ nominal_HIP_pressure_MPa = {process.hip_pressure_mpa:.6g}",
        "$",
        "$ This starter deck captures residual stress from CTE mismatch.",
        "$ High-temperature Ti plasticity/creep should be added for production use.",
        *hip_control_lines(mesh, process),
        *material_lines((SIC, TI64), include_thermal=True),
        *mesh_lines(mesh),
        "*END",
    ]


def write_text(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_prestress_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "axis",
        "core_area_mm2",
        "metal_area_mm2",
        "thermal_mismatch_strain",
        "sic_stress_mpa",
        "ti64_stress_mpa",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, box: BoxEncapsulation, mesh: StructuredMesh, rows: list[dict[str, float | str]]) -> None:
    sic_elements = sum(1 for _, pid, _ in mesh.elements if pid == SIC.pid)
    ti_elements = len(mesh.elements) - sic_elements
    lines = [
        "SiC/Ti-6Al-4V HIP prestress generator output",
        "",
        f"SiC core: {box.core_x_mm:g} x {box.core_y_mm:g} x {box.core_z_mm:g} mm",
        f"Ti shell thickness: {box.shell_thickness_mm:g} mm",
        f"Outer target: {box.outer_x_mm:g} x {box.outer_y_mm:g} x {box.outer_z_mm:g} mm",
        f"Nodes: {len(mesh.nodes)}",
        f"Elements: {len(mesh.elements)} ({sic_elements} SiC, {ti_elements} Ti64)",
        "",
        "Closed-form prestress estimate, compression is negative:",
    ]
    for row in rows:
        lines.append(
            f"{row['axis']}: SiC {float(row['sic_stress_mpa']):.3f} MPa, "
            f"Ti64 {float(row['ti64_stress_mpa']):.3f} MPa"
        )
    write_text(path, lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate LS-DYNA starter decks for HIP prestress of SiC encapsulated in Ti-6Al-4V."
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output" / "lsdyna_sic_ti64_hip")
    parser.add_argument("--sic-x", type=float, default=100.0)
    parser.add_argument("--sic-y", type=float, default=100.0)
    parser.add_argument("--sic-z", type=float, default=25.0)
    parser.add_argument("--ti-thickness", type=float, default=4.0)
    parser.add_argument("--hip-temp", type=float, default=920.0)
    parser.add_argument("--room-temp", type=float, default=25.0)
    parser.add_argument("--hip-pressure", type=float, default=100.0)
    parser.add_argument("--core-div-x", type=int, default=10)
    parser.add_argument("--core-div-y", type=int, default=10)
    parser.add_argument("--core-div-z", type=int, default=5)
    parser.add_argument("--shell-div", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    box = BoxEncapsulation(
        core_x_mm=args.sic_x,
        core_y_mm=args.sic_y,
        core_z_mm=args.sic_z,
        shell_thickness_mm=args.ti_thickness,
    )
    process = HipProcess(
        stress_free_temp_c=args.hip_temp,
        room_temp_c=args.room_temp,
        hip_pressure_mpa=args.hip_pressure,
    )
    mesh_spec = MeshSpec(
        core_divisions_x=args.core_div_x,
        core_divisions_y=args.core_div_y,
        core_divisions_z=args.core_div_z,
        shell_divisions=args.shell_div,
    )
    mesh = build_mesh(box, mesh_spec)
    rows = estimate_prestress(box, SIC, TI64, process)

    out_dir = args.out_dir
    write_text(out_dir / "hip_prestress.k", hip_deck_lines(mesh, process))
    write_text(out_dir / "ballistic_from_dynain_template.k", ballistic_template_lines())
    write_prestress_csv(out_dir / "prestress_estimate.csv", rows)
    write_summary(out_dir / "README.txt", box, mesh, rows)

    print(f"saved: {out_dir / 'hip_prestress.k'}")
    print(f"saved: {out_dir / 'ballistic_from_dynain_template.k'}")
    print(f"saved: {out_dir / 'prestress_estimate.csv'}")
    print(f"saved: {out_dir / 'README.txt'}")
    print()
    for row in rows:
        print(
            f"{row['axis']:>4}: "
            f"SiC {float(row['sic_stress_mpa']):9.3f} MPa, "
            f"Ti64 {float(row['ti64_stress_mpa']):9.3f} MPa"
        )


if __name__ == "__main__":
    main()
