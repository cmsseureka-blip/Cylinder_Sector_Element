from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon as MplPolygon, Rectangle
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from plate_element.cutcell import polygon_area  # noqa: E402
from plate_element.material import PlaneStressMaterial  # noqa: E402
from run_reference_strap_plate_comparison import (  # noqa: E402
    Element,
    Mesh,
    element_polygon,
    element_value,
    solve_strap_case,
)

OUT = ROOT / "output" / "strap_uniform_q4_cutcell_study"


@dataclass(frozen=True)
class Level:
    name: str
    n: int


@dataclass(frozen=True)
class Mode:
    key: str
    label: str
    trig_caps: bool


LEVELS = (
    Level("coarse", 4),
    Level("medium", 6),
    Level("fine", 9),
    Level("reference", 12),
)

MODES = (
    Mode("uniform_q4_cut", "uniform Q4 + cut cells", False),
    Mode("uniform_q4_trig_caps", "uniform Q4 + trig semicircular caps", True),
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    material = PlaneStressMaterial(young_modulus=2.0e11, poisson_ratio=0.30)
    rows: list[dict[str, float | int | str]] = []
    stored: dict[tuple[str, str], tuple[Mesh, np.ndarray]] = {}

    for level in LEVELS:
        for mode in MODES:
            mesh = build_uniform_q4_cutcell_strap(level.n, mode=mode)
            result = solve_strap_case(mesh, material)
            row = make_row(mode, level, mesh, result)
            rows.append(row)
            stored[(mode.key, level.name)] = (mesh, np.asarray(result["displacement"], dtype=float))
            print(format_console_row(row))

    add_reference_errors(rows, reference_mode="uniform_q4_trig_caps", reference_level="reference")
    write_csv(rows, OUT / "strap_uniform_q4_cutcell_results.csv")
    write_latex_table(rows, OUT / "strap_uniform_q4_cutcell_results_table.tex")
    draw_mesh_levels(stored, OUT / "strap_uniform_q4_cutcell_mesh_levels")
    draw_stress_levels(stored, material, OUT / "strap_uniform_q4_cutcell_stress_levels")
    draw_convergence(rows, OUT / "strap_uniform_q4_cutcell_convergence")


def build_uniform_q4_cutcell_strap(n: int, mode: Mode | None = None, target_h: float | None = None) -> Mesh:
    if mode is None:
        mode = MODES[0]
    if n < 1:
        raise ValueError("n must be positive")

    hole_radius = 0.0125
    arm_half_width = 0.03
    lower = np.array([0.03, 0.03])
    upper = np.array([0.03, 0.20])
    right = np.array([0.20, 0.03])
    holes = {
        "lower_fixed": lower,
        "upper_fixed": upper,
        "right_loaded": right,
    }
    length = 0.23
    if target_h is None:
        pitch_multiplier = max(1, int(round(n / 3.0)))
        h = 0.01 / pitch_multiplier
    else:
        h = float(target_h)
    divisions = int(round(length / h))
    h = length / divisions
    x_values = np.linspace(0.0, length, divisions + 1)
    y_values = np.linspace(0.0, length, divisions + 1)

    blue_patch_specs = (
        tuple(
            (
                label,
                center,
                blue_transition_patch_bounds(center, hole_radius, h, label=label, mode=mode.key),
            )
            for label, center in (
                ("lower", lower),
                ("upper", upper),
                ("right", right),
            )
        )
        if mode.trig_caps
        else ()
    )
    blue_patch_regions = [
        blue_transition_patch_region(center, hole_radius, bounds)
        for _, center, bounds in blue_patch_specs
    ]
    cap_annuli = semicircular_cap_annuli(
        hole_radius=hole_radius,
        arm_half_width=arm_half_width,
        upper=upper,
        right=right,
        target_h=h,
    ) if mode.trig_caps else []
    curved_features = tuple((center, hole_radius) for center in holes.values())
    domain = strap_domain_polygon(
        hole_radius=hole_radius,
        arm_half_width=arm_half_width,
        lower=lower,
        upper=upper,
        right=right,
        subtract_regions=[*cap_annuli, *blue_patch_regions],
    )

    nodes: list[tuple[float, float]] = []
    node_map: dict[tuple[float, float], int] = {}
    elements: list[Element] = []

    def add_node(point: np.ndarray | tuple[float, float]) -> int:
        x, y = np.asarray(point, dtype=float)
        key = (round(float(x), 10), round(float(y), 10))
        if key not in node_map:
            node_map[key] = len(nodes)
            nodes.append((float(x), float(y)))
        return node_map[key]

    if mode.trig_caps:
        add_semicircular_cap_elements(
            add_node,
            elements,
            center=upper,
            theta_start=0.0,
            theta_end=np.pi,
            r_inner=hole_radius,
            r_outer=arm_half_width,
            target_h=h,
            grid_axis="x",
        )
        add_semicircular_cap_elements(
            add_node,
            elements,
            center=right,
            theta_start=-0.5 * np.pi,
            theta_end=0.5 * np.pi,
            r_inner=hole_radius,
            r_outer=arm_half_width,
            target_h=h,
            grid_axis="y",
        )
        for _, center, bounds in blue_patch_specs:
            add_blue_transition_c5_patch(
                add_node,
                elements,
                center=center,
                radius=hole_radius,
                bounds=bounds,
                target_h=h,
            )

    min_area = 1.0e-6 * h * h
    full_area_tol = 1.0e-8 * h * h
    cut_polygons: list[Polygon] = []
    for ix in range(divisions):
        for iy in range(divisions):
            x0, x1 = float(x_values[ix]), float(x_values[ix + 1])
            y0, y1 = float(y_values[iy]), float(y_values[iy + 1])
            square = box(x0, y0, x1, y1)
            clipped = domain.intersection(square)
            if clipped.is_empty:
                continue
            for polygon in polygon_parts(clipped):
                if polygon.area <= min_area:
                    continue
                corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
                if abs(polygon.area - h * h) <= full_area_tol:
                    elements.append(Element("Q4", tuple(add_node(point) for point in corners)))
                    continue
                cut_polygons.append(polygon)

    processed_cut_polygons = (
        merge_small_hole_cut_polygons(
            cut_polygons,
            hole_centers=holes.values(),
            hole_radius=hole_radius,
            h=h,
        )
        if mode.trig_caps
        else cut_polygons
    )
    for polygon in processed_cut_polygons:
        simplified = polygon.simplify(0.002 * h, preserve_topology=True)
        if not isinstance(simplified, Polygon):
            simplified = polygon
        coords = clean_polygon_coords(
            np.asarray(simplified.exterior.coords[:-1], dtype=float),
            tolerance=1.0e-10,
            keep_collinear=mode.trig_caps,
        )
        if mode.trig_caps:
            coords = compress_curved_feature_vertices(coords, curved_features=curved_features, h=h)
        else:
            coords = compress_hole_arc_vertices(
                coords,
                hole_centers=holes.values(),
                hole_radius=hole_radius,
                h=h,
            )
        if mode.trig_caps:
            coords = normalize_curved_cut_cell_to_c5(coords, curved_features=curved_features, h=h)
        if len(coords) < 3 or abs(polygon_area(coords)) <= min_area:
            continue
        elements.append(Element(f"C{len(coords)}", tuple(add_node(point) for point in coords)))

    compact = compact_mesh(nodes, elements)
    compact_nodes = compact[0]
    compact_elements = split_axis_aligned_edges_at_existing_nodes(compact_nodes, compact[1])
    if mode.trig_caps:
        compact_nodes, compact_elements = normalize_cut_elements_to_c5(
            compact_nodes,
            compact_elements,
            curved_features=curved_features,
            h=h,
        )
    hole_nodes = collect_hole_boundary_nodes(compact_nodes, holes, hole_radius, tolerance=max(5.0e-5, 0.03 * h))

    return Mesh(
        nodes=compact_nodes,
        elements=compact_elements,
        hole_nodes=hole_nodes,
        metadata={
            "mode": mode.key,
            "N": n,
            "hole_radius": hole_radius,
            "arm_half_width": arm_half_width,
            "inner_fillet_radius": 0.0,
            "q4_target_h": h,
            "vertical_q4_columns": divisions,
            "horizontal_q4_rows": divisions,
            "q": 10.0,
            "thickness": 0.01,
        },
    )


def strap_domain_polygon(
    *,
    hole_radius: float,
    arm_half_width: float,
    lower: np.ndarray,
    upper: np.ndarray,
    right: np.ndarray,
    subtract_regions: list[Polygon] | None = None,
) -> Polygon:
    resolution = 80
    vertical_arm = box(0.0, 0.0, 2.0 * arm_half_width, upper[1])
    horizontal_arm = box(0.0, 0.0, right[0], 2.0 * arm_half_width)
    upper_cap = Point(float(upper[0]), float(upper[1])).buffer(arm_half_width, resolution=resolution).intersection(
        box(-1.0, float(upper[1]), 1.0, 1.0)
    )
    right_cap = Point(float(right[0]), float(right[1])).buffer(arm_half_width, resolution=resolution).intersection(
        box(float(right[0]), -1.0, 1.0, 1.0)
    )
    solid = unary_union([vertical_arm, horizontal_arm, upper_cap, right_cap])
    holes = unary_union([Point(float(center[0]), float(center[1])).buffer(hole_radius, resolution=resolution) for center in (lower, upper, right)])
    domain = solid.difference(holes)
    if subtract_regions:
        domain = domain.difference(unary_union(subtract_regions))
    if isinstance(domain, MultiPolygon):
        domain = max(domain.geoms, key=lambda item: item.area)
    if not isinstance(domain, Polygon):
        raise TypeError(f"unexpected domain geometry: {domain.geom_type}")
    return domain


def semicircular_cap_annuli(
    *,
    hole_radius: float,
    arm_half_width: float,
    upper: np.ndarray,
    right: np.ndarray,
    target_h: float,
) -> list[Polygon]:
    return [
        annulus_sector_polygon(
            upper,
            cap_radii_for_background_grid(float(upper[0]), hole_radius, arm_half_width, target_h),
            0.0,
            np.pi,
            target_h,
        ),
        annulus_sector_polygon(
            right,
            cap_radii_for_background_grid(float(right[1]), hole_radius, arm_half_width, target_h),
            -0.5 * np.pi,
            0.5 * np.pi,
            target_h,
        ),
    ]


def annulus_sector_polygon(
    center: np.ndarray,
    radii: np.ndarray,
    theta_start: float,
    theta_end: float,
    target_h: float,
) -> Polygon:
    r_inner = float(radii[0])
    r_outer = float(radii[-1])
    theta = cap_theta_values(theta_start, theta_end, r_outer, target_h)
    outer = np.column_stack([center[0] + r_outer * np.cos(theta), center[1] + r_outer * np.sin(theta)])
    end_radial = np.column_stack(
        [
            center[0] + radii[-2:0:-1] * np.cos(theta[-1]),
            center[1] + radii[-2:0:-1] * np.sin(theta[-1]),
        ]
    )
    inner = np.column_stack([center[0] + r_inner * np.cos(theta[::-1]), center[1] + r_inner * np.sin(theta[::-1])])
    start_radial = np.column_stack(
        [
            center[0] + radii[1:-1] * np.cos(theta[0]),
            center[1] + radii[1:-1] * np.sin(theta[0]),
        ]
    )
    return Polygon(np.vstack([outer, end_radial, inner, start_radial]))


def cap_theta_values(theta_start: float, theta_end: float, r_outer: float, target_h: float) -> np.ndarray:
    arc_length = r_outer * abs(theta_end - theta_start)
    sector_count = max(2, int(np.ceil(arc_length / (2.0 * target_h))))
    return np.linspace(theta_start, theta_end, 2 * sector_count + 1)


def cap_radii(r_inner: float, r_outer: float, target_h: float) -> np.ndarray:
    return np.asarray([r_inner, r_outer], dtype=float)


def cap_radii_for_background_grid(
    center_coordinate: float,
    r_inner: float,
    r_outer: float,
    target_h: float,
) -> np.ndarray:
    values = {round(float(r_inner), 12), round(float(r_outer), 12)}
    lower = center_coordinate - r_outer
    upper = center_coordinate + r_outer
    k0 = int(np.floor(lower / target_h)) - 1
    k1 = int(np.ceil(upper / target_h)) + 1
    for k in range(k0, k1 + 1):
        coordinate = k * target_h
        radius = abs(coordinate - center_coordinate)
        if r_inner + 1.0e-10 < radius < r_outer - 1.0e-10:
            values.add(round(float(radius), 12))
    return np.asarray(sorted(values), dtype=float)


def add_semicircular_cap_elements(
    add_node,
    elements: list[Element],
    *,
    center: np.ndarray,
    theta_start: float,
    theta_end: float,
    r_inner: float,
    r_outer: float,
    target_h: float,
    grid_axis: str,
) -> None:
    theta_values = cap_theta_values(theta_start, theta_end, r_outer, target_h)
    center_coordinate = float(center[0] if grid_axis == "x" else center[1])
    radii = cap_radii_for_background_grid(center_coordinate, r_inner, r_outer, target_h)
    radial_layers = len(radii) - 1
    grid: list[list[int]] = []
    for radius in radii:
        row = []
        for theta in theta_values:
            row.append(add_node(center + radius * np.array([np.cos(theta), np.sin(theta)], dtype=float)))
        grid.append(row)

    for layer in range(radial_layers):
        for index in range(0, len(theta_values) - 1, 2):
            angle = float(theta_values[index + 2] - theta_values[index])
            elements.append(
                Element(
                    "AS6",
                    (
                        grid[layer][index],
                        grid[layer + 1][index],
                        grid[layer][index + 1],
                        grid[layer + 1][index + 1],
                        grid[layer][index + 2],
                        grid[layer + 1][index + 2],
                    ),
                    angle,
                    (float(center[0]), float(center[1])),
                )
            )


def blue_transition_patch_region(center: np.ndarray, radius: float, bounds: tuple[float, float, float, float]) -> Polygon:
    x0, x1, y0, y1 = bounds
    return box(x0, y0, x1, y1).difference(Point(float(center[0]), float(center[1])).buffer(radius, resolution=80))


def add_blue_transition_c5_patch(
    add_node,
    elements: list[Element],
    *,
    center: np.ndarray,
    radius: float,
    bounds: tuple[float, float, float, float],
    target_h: float,
) -> None:
    angles = blue_transition_patch_boundary_angles(center, radius, bounds, target_h)
    for a0, a1 in zip(angles[:-1], angles[1:]):
        a_mid = 0.5 * (a0 + a1)
        p0 = center + radius * np.array([np.cos(a0), np.sin(a0)], dtype=float)
        pm = center + radius * np.array([np.cos(a_mid), np.sin(a_mid)], dtype=float)
        p1 = center + radius * np.array([np.cos(a1), np.sin(a1)], dtype=float)
        q0 = ray_rectangle_intersection(center, a0, bounds)
        q1 = ray_rectangle_intersection(center, a1, bounds)
        if q0 is None or q1 is None:
            continue
        coords = np.vstack([p0, pm, p1, q1, q0])
        if abs(polygon_area(coords)) <= 1.0e-10 * target_h * target_h:
            continue
        elements.append(Element("C5", tuple(add_node(point) for point in coords)))


def blue_transition_patch_boundary_angles(
    center: np.ndarray,
    radius: float,
    bounds: tuple[float, float, float, float],
    target_h: float,
) -> np.ndarray:
    start, end = blue_transition_angle_range(center, bounds)
    x0, x1, y0, y1 = bounds
    values = [start, end]
    edge_points = []
    for x in grid_edge_values(x0, x1, target_h):
        edge_points.append((x, y0))
        edge_points.append((x, y1))
    for y in grid_edge_values(y0, y1, target_h):
        edge_points.append((x0, y))
        edge_points.append((x1, y))
    cx, cy = float(center[0]), float(center[1])
    for x, y in edge_points:
        if (x0 - 1.0e-12 <= x <= x1 + 1.0e-12) and (y0 - 1.0e-12 <= y <= y1 + 1.0e-12):
            if np.hypot(x - cx, y - cy) <= radius + 1.0e-10:
                continue
            angle = float(np.arctan2(y - cy, x - cx))
            angle = (angle + 2.0 * np.pi) % (2.0 * np.pi)
            if end <= 2.0 * np.pi + 1.0e-12 and angle < start - 1.0e-12:
                angle += 2.0 * np.pi
            if start - 1.0e-12 <= angle <= end + 1.0e-12:
                values.append(angle)
    rounded = sorted({round(float(value), 10) for value in values})
    if rounded[0] > start + 1.0e-10:
        rounded.insert(0, start)
    if rounded[-1] < end - 1.0e-10:
        rounded.append(end)
    return np.asarray(rounded, dtype=float)


def grid_edge_values(lo: float, hi: float, target_h: float) -> np.ndarray:
    k0 = int(np.ceil((lo - 1.0e-12) / target_h))
    k1 = int(np.floor((hi + 1.0e-12) / target_h))
    values = [lo, hi]
    values.extend(k * target_h for k in range(k0, k1 + 1) if lo + 1.0e-12 < k * target_h < hi - 1.0e-12)
    return np.asarray(sorted({round(float(value), 12) for value in values}), dtype=float)


def blue_transition_angle_range(center: np.ndarray, bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    _, x1, _, y1 = bounds
    cx, cy = float(center[0]), float(center[1])
    if abs(y1 - cy) <= 1.0e-12:
        return np.pi, 2.0 * np.pi
    if abs(x1 - cx) <= 1.0e-12:
        return 0.5 * np.pi, 1.5 * np.pi
    return 0.0, 2.0 * np.pi


def polygon_parts(geometry) -> list[Polygon]:
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return [part for part in geometry.geoms if isinstance(part, Polygon)]
    return []


def clean_polygon_coords(coords: np.ndarray, *, tolerance: float, keep_collinear: bool = False) -> np.ndarray:
    if len(coords) <= 3:
        return coords
    points = [coords[0]]
    for point in coords[1:]:
        if np.linalg.norm(point - points[-1]) > tolerance:
            points.append(point)
    if len(points) > 1 and np.linalg.norm(points[0] - points[-1]) <= tolerance:
        points.pop()
    if keep_collinear:
        return np.asarray(points, dtype=float)

    changed = True
    while changed and len(points) > 3:
        changed = False
        filtered = []
        for i, point in enumerate(points):
            prev_point = points[i - 1]
            next_point = points[(i + 1) % len(points)]
            if point_line_distance(point, prev_point, next_point) <= tolerance:
                changed = True
                continue
            filtered.append(point)
        points = filtered
    return np.asarray(points, dtype=float)


def point_line_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    segment = b - a
    length = float(np.linalg.norm(segment))
    if length <= 1.0e-14:
        return float(np.linalg.norm(point - a))
    return abs(float(np.cross(segment, point - a))) / length


def merge_small_hole_cut_polygons(
    polygons: list[Polygon],
    *,
    hole_centers,
    hole_radius: float,
    h: float,
) -> list[Polygon]:
    merged = list(polygons)
    changed = True
    small_area = 0.18 * h * h
    while changed:
        changed = False
        for index, polygon in enumerate(list(merged)):
            if polygon.area >= small_area or not polygon_has_hole_arc(polygon, hole_centers, hole_radius, h):
                continue
            neighbor = best_shared_edge_neighbor(index, merged)
            if neighbor is None:
                continue
            i0, i1 = sorted((index, neighbor), reverse=True)
            union = merged[i0].union(merged[i1])
            del merged[i0]
            del merged[i1]
            merged.extend(part for part in polygon_parts(union) if part.area > 1.0e-12)
            changed = True
            break
    return merged


def polygon_has_hole_arc(
    polygon: Polygon,
    hole_centers,
    hole_radius: float,
    h: float,
) -> bool:
    coords = np.asarray(polygon.exterior.coords[:-1], dtype=float)
    _, mask = find_hole_arc_run(coords, hole_centers, hole_radius, h)
    return bool(mask is not None and np.count_nonzero(mask) >= 2)


def best_shared_edge_neighbor(index: int, polygons: list[Polygon]) -> int | None:
    polygon = polygons[index]
    best_index = None
    best_length = 0.0
    for other_index, other in enumerate(polygons):
        if other_index == index:
            continue
        if not polygon.touches(other):
            continue
        shared = polygon.boundary.intersection(other.boundary).length
        if shared > best_length:
            best_length = shared
            best_index = other_index
    return best_index if best_length > 1.0e-10 else None


def compress_hole_arc_vertices(
    coords: np.ndarray,
    *,
    hole_centers,
    hole_radius: float,
    h: float,
) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    center, on_arc = find_hole_arc_run(coords, hole_centers, hole_radius, h)
    if center is None or on_arc is None:
        return coords
    if np.count_nonzero(on_arc) < 2:
        return coords

    if on_arc[0] and on_arc[-1] and np.any(~on_arc):
        first_non_arc = int(np.where(~on_arc)[0][0])
        coords = np.vstack([coords[first_non_arc:], coords[:first_non_arc]])
        on_arc = np.concatenate([on_arc[first_non_arc:], on_arc[:first_non_arc]])

    compressed: list[np.ndarray] = []
    index = 0
    while index < len(coords):
        if not on_arc[index]:
            compressed.append(coords[index])
            index += 1
            continue
        start = index
        while index < len(coords) and on_arc[index]:
            index += 1
        run = coords[start:index]
        if len(run) < 2:
            compressed.append(project_to_circle(run[0], center, hole_radius))
            continue
        p0 = project_to_circle(run[0], center, hole_radius)
        p1 = project_to_circle(run[-1], center, hole_radius)
        pm = circular_arc_midpoint(p0, p1, center, hole_radius)
        compressed.extend([p0, pm, p1])
    return remove_repeated_vertices(np.asarray(compressed, dtype=float), tolerance=1.0e-10)


def compress_curved_feature_vertices(
    coords: np.ndarray,
    *,
    curved_features,
    h: float,
) -> np.ndarray:
    result = np.asarray(coords, dtype=float)
    for center, radius in curved_features:
        result = compress_hole_arc_vertices(
            result,
            hole_centers=[center],
            hole_radius=float(radius),
            h=h,
        )
    return result


def normalize_curved_cut_cell_to_c5(
    coords: np.ndarray,
    *,
    curved_features,
    h: float,
) -> np.ndarray:
    result = np.asarray(coords, dtype=float)
    best = result
    best_count = len(result)
    for center, radius in curved_features:
        candidate = normalize_hole_cut_cell_to_c5(
            result,
            hole_centers=[center],
            hole_radius=float(radius),
            h=h,
        )
        if len(candidate) == 5:
            return candidate
        if len(candidate) < best_count:
            best = candidate
            best_count = len(candidate)
    return best


def normalize_hole_cut_cell_to_c5(
    coords: np.ndarray,
    *,
    hole_centers,
    hole_radius: float,
    h: float,
) -> np.ndarray:
    center, on_arc = find_hole_arc_run(coords, hole_centers, hole_radius, h)
    if center is None or on_arc is None:
        return coords
    if np.count_nonzero(on_arc) < 2:
        return coords

    coords = compress_hole_arc_vertices(coords, hole_centers=[center], hole_radius=hole_radius, h=h)
    center, on_arc = find_hole_arc_run(coords, [center], hole_radius, h)
    if center is None or on_arc is None or np.count_nonzero(on_arc) < 2:
        return coords

    if on_arc[0] and on_arc[-1] and np.any(~on_arc):
        first_non_arc = int(np.where(~on_arc)[0][0])
        coords = np.vstack([coords[first_non_arc:], coords[:first_non_arc]])
        on_arc = np.concatenate([on_arc[first_non_arc:], on_arc[:first_non_arc]])

    arc_indices = np.where(on_arc)[0]
    start = int(arc_indices[0])
    end = int(arc_indices[-1]) + 1
    if not np.all(on_arc[start:end]):
        return coords

    arc = coords[start:end]
    p0 = project_to_circle(arc[0], center, hole_radius)
    p2 = project_to_circle(arc[-1], center, hole_radius)
    p1 = circular_arc_midpoint(p0, p2, center, hole_radius)
    straight = np.vstack([coords[end:], coords[:start]])
    straight = remove_repeated_vertices(straight, tolerance=1.0e-10)
    if len(straight) == 0:
        return coords
    if len(straight) == 1:
        straight = np.vstack([straight[0], auxiliary_c5_straight_point(straight[0], p0, p2, h)])
    elif len(straight) > 2:
        straight = np.vstack([straight[0], straight[-1]])

    c5 = np.vstack([p0, p1, p2, straight[0], straight[1]])
    if polygon_area(c5) < 0.0:
        c5 = c5[::-1]
    return remove_repeated_vertices(c5, tolerance=1.0e-10)


def auxiliary_c5_straight_point(point: np.ndarray, p0: np.ndarray, p2: np.ndarray, h: float) -> np.ndarray:
    midpoint = 0.5 * (p0 + p2)
    direction = point - midpoint
    norm = float(np.linalg.norm(direction))
    if norm <= 1.0e-14:
        direction = np.array([1.0, 0.0])
        norm = 1.0
    return point + 0.5 * h * direction / norm


def find_hole_arc_run(
    coords: np.ndarray,
    hole_centers,
    hole_radius: float,
    h: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    tolerance = max(1.0e-7, 0.05 * h)
    best_center = None
    best_mask = None
    best_count = 0
    for center in hole_centers:
        center = np.asarray(center, dtype=float)
        distances = np.linalg.norm(coords - center, axis=1)
        mask = np.abs(distances - hole_radius) <= tolerance
        count = int(np.count_nonzero(mask))
        if count > best_count:
            best_center = center
            best_mask = mask
            best_count = count
    return (best_center, best_mask) if best_count >= 2 else (None, None)


def project_to_circle(point: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    direction = np.asarray(point, dtype=float) - center
    norm = float(np.linalg.norm(direction))
    if norm <= 1.0e-14:
        return np.asarray(point, dtype=float)
    return center + radius * direction / norm


def circular_arc_midpoint(p0: np.ndarray, p1: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    a0 = float(np.arctan2(p0[1] - center[1], p0[0] - center[0]))
    a1 = float(np.arctan2(p1[1] - center[1], p1[0] - center[0]))
    delta = (a1 - a0 + np.pi) % (2.0 * np.pi) - np.pi
    angle = a0 + 0.5 * delta
    return center + radius * np.array([np.cos(angle), np.sin(angle)], dtype=float)


def remove_repeated_vertices(coords: np.ndarray, *, tolerance: float) -> np.ndarray:
    if len(coords) <= 1:
        return coords
    points = [coords[0]]
    for point in coords[1:]:
        if np.linalg.norm(point - points[-1]) > tolerance:
            points.append(point)
    if len(points) > 1 and np.linalg.norm(points[0] - points[-1]) <= tolerance:
        points.pop()
    return np.asarray(points, dtype=float)


def compact_mesh(nodes: list[tuple[float, float]], elements: list[Element]) -> tuple[np.ndarray, tuple[Element, ...]]:
    used = sorted({node for element in elements for node in element.conn})
    remap = {old: new for new, old in enumerate(used)}
    compact_nodes = np.asarray([nodes[old] for old in used], dtype=float)
    compact_elements = tuple(
        Element(element.kind, tuple(remap[node] for node in element.conn), element.angle, element.center)
        for element in elements
    )
    return compact_nodes, compact_elements


def normalize_cut_elements_to_c5(
    nodes: np.ndarray,
    elements: tuple[Element, ...],
    *,
    curved_features,
    h: float,
) -> tuple[np.ndarray, tuple[Element, ...]]:
    node_list = [tuple(point) for point in np.asarray(nodes, dtype=float)]
    node_map = {(round(float(x), 10), round(float(y), 10)): index for index, (x, y) in enumerate(node_list)}
    curved_features = tuple((np.asarray(center, dtype=float), float(radius)) for center, radius in curved_features)

    def add_node(point: np.ndarray) -> int:
        x, y = np.asarray(point, dtype=float)
        key = (round(float(x), 10), round(float(y), 10))
        if key not in node_map:
            node_map[key] = len(node_list)
            node_list.append((float(x), float(y)))
        return node_map[key]

    normalized: list[Element] = []
    for element in elements:
        if not element.kind.startswith("C"):
            normalized.append(element)
            continue
        coords = np.asarray([node_list[node] for node in element.conn], dtype=float)
        c5 = normalize_curved_cut_cell_to_c5(
            coords,
            curved_features=curved_features,
            h=h,
        )
        if len(c5) != 5:
            normalized.append(element)
            continue
        normalized.append(Element("C5", tuple(add_node(point) for point in c5), element.angle, element.center))

    return np.asarray(node_list, dtype=float), tuple(normalized)


def split_axis_aligned_edges_at_existing_nodes(
    nodes: np.ndarray,
    elements: tuple[Element, ...],
    *,
    tolerance: float = 1.0e-10,
) -> tuple[Element, ...]:
    x_bins: dict[int, list[int]] = {}
    y_bins: dict[int, list[int]] = {}
    for node_id, point in enumerate(nodes):
        x_key = round_key(float(point[0]), tolerance)
        y_key = round_key(float(point[1]), tolerance)
        x_bins.setdefault(x_key, []).append(node_id)
        y_bins.setdefault(y_key, []).append(node_id)

    split_elements: list[Element] = []
    for element in elements:
        if element.kind == "AS6":
            split_elements.append(element)
            continue
        new_conn: list[int] = []
        conn = list(element.conn)
        for index, node_a in enumerate(conn):
            node_b = conn[(index + 1) % len(conn)]
            new_conn.append(node_a)
            inserted = nodes_on_axis_aligned_segment(
                nodes,
                node_a,
                node_b,
                x_bins=x_bins,
                y_bins=y_bins,
                tolerance=tolerance,
            )
            new_conn.extend(inserted)
        if len(new_conn) == len(conn):
            split_elements.append(element)
        else:
            if element.kind == "Q4" and len(new_conn) == 4:
                kind = "Q4"
            else:
                kind = f"C{len(new_conn)}"
            split_elements.append(Element(kind, tuple(new_conn), element.angle, element.center))
    return tuple(split_elements)


def round_key(value: float, tolerance: float) -> int:
    return int(round(value / tolerance))


def nodes_on_axis_aligned_segment(
    nodes: np.ndarray,
    node_a: int,
    node_b: int,
    *,
    x_bins: dict[int, list[int]],
    y_bins: dict[int, list[int]],
    tolerance: float,
) -> list[int]:
    a = nodes[node_a]
    b = nodes[node_b]
    dx = float(b[0] - a[0])
    dy = float(b[1] - a[1])
    if abs(dx) <= tolerance and abs(dy) <= tolerance:
        return []
    if abs(dy) <= tolerance:
        candidates = y_bins.get(round_key(float(a[1]), tolerance), [])
        lo, hi = sorted((float(a[0]), float(b[0])))
        selected = [
            node
            for node in candidates
            if node not in {node_a, node_b}
            and lo + tolerance < float(nodes[node, 0]) < hi - tolerance
            and abs(float(nodes[node, 1]) - float(a[1])) <= tolerance
        ]
        selected.sort(key=lambda node: float(nodes[node, 0]), reverse=dx < 0.0)
        return selected
    if abs(dx) <= tolerance:
        candidates = x_bins.get(round_key(float(a[0]), tolerance), [])
        lo, hi = sorted((float(a[1]), float(b[1])))
        selected = [
            node
            for node in candidates
            if node not in {node_a, node_b}
            and lo + tolerance < float(nodes[node, 1]) < hi - tolerance
            and abs(float(nodes[node, 0]) - float(a[0])) <= tolerance
        ]
        selected.sort(key=lambda node: float(nodes[node, 1]), reverse=dy < 0.0)
        return selected
    return []


def collect_hole_boundary_nodes(
    nodes: np.ndarray,
    centers: dict[str, np.ndarray],
    radius: float,
    *,
    tolerance: float,
) -> dict[str, tuple[int, ...]]:
    result = {}
    for label, center in centers.items():
        distances = np.linalg.norm(nodes - center, axis=1)
        ids = np.where(np.abs(distances - radius) <= tolerance)[0]
        if len(ids) < 8:
            raise ValueError(f"not enough boundary nodes detected for {label}: {len(ids)}")
        angles = np.unwrap(np.arctan2(nodes[ids, 1] - center[1], nodes[ids, 0] - center[0]))
        result[label] = tuple(int(ids[index]) for index in np.argsort(angles))
    return result


def make_row(
    mode: Mode,
    level: Level,
    mesh: Mesh,
    result: dict[str, float | str | np.ndarray],
) -> dict[str, float | int | str]:
    q4_areas = q4_cell_areas(mesh)
    cut_counts = cut_cell_counts(mesh)
    return {
        "example": "strap_plate",
        "level": level.name,
        "N": level.n,
        "mesh_mode": mode.key,
        "mesh_label": mode.label,
        "nodes": int(result["nodes"]),
        "dofs": int(result["dofs"]),
        "q4_elements": int(result["q4_elements"]),
        "cut_cell_elements": int(result["cut_cell_elements"]),
        "cut_cell5_elements": int(result["cut_cell5_elements"]),
        "annular_sector6_elements": int(result["annular_sector6_elements"]),
        "max_cut_cell_nodes": max(cut_counts) if cut_counts else 0,
        "q4_target_h": float(mesh.metadata["q4_target_h"]),
        "q4_area_min": float(np.min(q4_areas)) if len(q4_areas) else float("nan"),
        "q4_area_max": float(np.max(q4_areas)) if len(q4_areas) else float("nan"),
        "q4_area_cv": float(np.std(q4_areas) / np.mean(q4_areas)) if len(q4_areas) else float("nan"),
        "q4_max_aspect": float(result["q4_max_aspect"]),
        "q4_mean_aspect": float(result["q4_mean_aspect"]),
        "strain_energy": float(result["strain_energy"]),
        "point_p_von_mises": float(result["point_p_von_mises"]),
        "max_von_mises": float(result["max_von_mises"]),
        "total_vertical_reaction": float(result["total_vertical_reaction"]),
        "total_reference_load": float(result["total_reference_load"]),
    }


def q4_cell_areas(mesh: Mesh) -> np.ndarray:
    areas = []
    for element in mesh.elements:
        if element.kind != "Q4":
            continue
        areas.append(abs(polygon_area(mesh.nodes[list(element.conn)])))
    return np.asarray(areas, dtype=float)


def cut_cell_counts(mesh: Mesh) -> list[int]:
    return [len(element.conn) for element in mesh.elements if element.kind.startswith("C")]


def add_reference_errors(
    rows: list[dict[str, float | int | str]],
    *,
    reference_mode: str,
    reference_level: str,
) -> None:
    reference = next(row for row in rows if row["mesh_mode"] == reference_mode and row["level"] == reference_level)
    for metric in ("strain_energy", "point_p_von_mises", "max_von_mises"):
        ref = abs(float(reference[metric]))
        for row in rows:
            row[f"err_{metric}_ref"] = abs(float(row[metric]) - ref) / ref if ref > 0.0 else float("nan")


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_latex_table(rows: list[dict[str, float | int | str]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{lllrrrrrrrr}",
        r"\hline",
        r"Mesh & Level & $N$ & DOF & Q4 & Cut & C5 & AS6 & $h$ & $U$ & $e_U$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} & {} & {:.4e} & {:.4e} & {:.3e} \\\\".format(
                row["mesh_label"],
                row["level"],
                int(row["N"]),
                int(row["dofs"]),
                int(row["q4_elements"]),
                int(row["cut_cell_elements"]),
                int(row["cut_cell5_elements"]),
                int(row["annular_sector6_elements"]),
                float(row["q4_target_h"]),
                float(row["strain_energy"]),
                float(row["err_strain_energy_ref"]),
            )
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def draw_mesh_levels(stored: dict[tuple[str, str], tuple[Mesh, np.ndarray]], stem: Path) -> None:
    names = ("coarse", "fine")
    fig, axes = plt.subplots(len(MODES), len(names), figsize=(8.8, 8.2), constrained_layout=True)
    for iy, mode in enumerate(MODES):
        for ix, name in enumerate(names):
            ax = axes[iy, ix]
            mesh, _ = stored[(mode.key, name)]
            ax.set_aspect("equal")
            ax.axis("off")
            for element in mesh.elements:
                poly = element_polygon(mesh, element)
                face, edge, lw = mesh_cell_style(mesh, element)
                ax.add_patch(MplPolygon(poly, closed=True, facecolor=face, edgecolor=edge, linewidth=lw))
            draw_hole_boundaries(ax, mesh)
            ax.set_title(f"{mode.label}, {name}, N={mesh.metadata['N']}", fontsize=9)
            ax.set_xlim(-0.01, 0.24)
            ax.set_ylim(-0.01, 0.24)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_single_mesh(ax, mesh: Mesh) -> None:
        ax.set_aspect("equal")
        ax.axis("off")
        for element in mesh.elements:
            poly = element_polygon(mesh, element)
            face, edge, lw = mesh_cell_style(mesh, element)
            ax.add_patch(MplPolygon(poly, closed=True, facecolor=face, edgecolor=edge, linewidth=lw))
        draw_hole_boundaries(ax, mesh)


def mesh_cell_style(mesh: Mesh, element: Element) -> tuple[str, str, float]:
    if element.kind == "Q4":
        return "#ffffff", "#6f6f6f", 0.18
    if element.kind == "AS6":
        return "#ffd8bd", "#c2410c", 0.42
    if element.kind == "C5":
        return "#d9ecff", "#2b6cb0", 0.30
    if element.kind.startswith("C"):
        return "#f7fbff", "#7a8da3", 0.18
    return "#ffffff", "#6f6f6f", 0.18


def draw_hole_boundaries(ax, mesh: Mesh) -> None:
    radius = float(mesh.metadata["hole_radius"])
    centers = (
        np.array([0.03, 0.03]),
        np.array([0.03, 0.20]),
        np.array([0.20, 0.03]),
    )
    for center in centers:
        ax.add_patch(
            Circle(
                (float(center[0]), float(center[1])),
                radius,
                facecolor="white",
                edgecolor="#2b6cb0",
                linewidth=0.46,
                zorder=9,
            )
        )


def draw_square_blue_overlay(ax, mesh: Mesh) -> None:
    h = float(mesh.metadata["q4_target_h"])
    radius = float(mesh.metadata["hole_radius"])
    mode = str(mesh.metadata.get("mode", ""))
    centers = (
        ("lower", np.array([0.03, 0.03])),
        ("upper", np.array([0.03, 0.20])),
        ("right", np.array([0.20, 0.03])),
    )
    for label, center in centers:
        bounds = blue_transition_patch_bounds(center, radius, h, label=label, mode=mode)
        draw_blue_transition_patch(ax, center, radius, bounds)
    draw_hole_boundaries(ax, mesh)


def blue_transition_patch_bounds(
    center: np.ndarray,
    radius: float,
    h: float,
    *,
    label: str,
    mode: str,
) -> tuple[float, float, float, float]:
    half_cells = max(1, int(np.ceil(radius / h)))
    anchor_ix = int(round(float(center[0]) / h))
    anchor_iy = int(round(float(center[1]) / h))
    ix0 = anchor_ix - half_cells
    ix1 = anchor_ix + half_cells
    iy0 = anchor_iy - half_cells
    iy1 = anchor_iy + half_cells
    if mode == "uniform_q4_trig_caps" and label == "upper":
        iy1 = anchor_iy
    if mode == "uniform_q4_trig_caps" and label == "right":
        ix1 = anchor_ix
    return (
        max(0.0, ix0 * h),
        min(0.23, ix1 * h),
        max(0.0, iy0 * h),
        min(0.23, iy1 * h),
    )


def draw_blue_transition_patch(
    ax,
    center: np.ndarray,
    radius: float,
    bounds: tuple[float, float, float, float],
) -> None:
    x0, x1, y0, y1 = bounds
    if x1 <= x0 or y1 <= y0:
        return
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            facecolor="#d9ecff",
            edgecolor="#2b6cb0",
            linewidth=0.34,
            zorder=8,
        )
    )
    for angle in transition_patch_angles(center, bounds):
        endpoint = ray_rectangle_intersection(center, angle, bounds)
        if endpoint is None:
            continue
        inner = center + radius * np.array([np.cos(angle), np.sin(angle)], dtype=float)
        if np.linalg.norm(endpoint - center) <= radius + 1.0e-12:
            continue
        ax.plot(
            [float(inner[0]), float(endpoint[0])],
            [float(inner[1]), float(endpoint[1])],
            color="#2b6cb0",
            linewidth=0.30,
            zorder=8.5,
        )


def transition_patch_angles(center: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1 = bounds
    cx, cy = float(center[0]), float(center[1])
    angles = []
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    for x, y in corners:
        angles.append(np.arctan2(y - cy, x - cx))
    for x in np.linspace(x0, x1, 5):
        if abs(y0 - cy) > 1.0e-12:
            angles.append(np.arctan2(y0 - cy, x - cx))
        if abs(y1 - cy) > 1.0e-12:
            angles.append(np.arctan2(y1 - cy, x - cx))
    for y in np.linspace(y0, y1, 5):
        if abs(x0 - cx) > 1.0e-12:
            angles.append(np.arctan2(y - cy, x0 - cx))
        if abs(x1 - cx) > 1.0e-12:
            angles.append(np.arctan2(y - cy, x1 - cx))
    normalized = sorted({round(float((angle + 2.0 * np.pi) % (2.0 * np.pi)), 10) for angle in angles})
    return np.asarray(normalized, dtype=float)


def ray_rectangle_intersection(
    center: np.ndarray,
    angle: float,
    bounds: tuple[float, float, float, float],
) -> np.ndarray | None:
    x0, x1, y0, y1 = bounds
    cx, cy = float(center[0]), float(center[1])
    dx = float(np.cos(angle))
    dy = float(np.sin(angle))
    candidates = []
    if abs(dx) > 1.0e-14:
        for x in (x0, x1):
            t = (x - cx) / dx
            y = cy + t * dy
            if t > 0.0 and y0 - 1.0e-12 <= y <= y1 + 1.0e-12:
                candidates.append((t, np.array([x, y], dtype=float)))
    if abs(dy) > 1.0e-14:
        for y in (y0, y1):
            t = (y - cy) / dy
            x = cx + t * dx
            if t > 0.0 and x0 - 1.0e-12 <= x <= x1 + 1.0e-12:
                candidates.append((t, np.array([x, y], dtype=float)))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def is_diagonal_hole_candidate_cell(mesh: Mesh, element: Element) -> bool:
    if element.kind != "Q4":
        return False
    coords = mesh.nodes[list(element.conn)]
    centroid = np.mean(coords, axis=0)
    radius = float(mesh.metadata["hole_radius"])
    h = float(mesh.metadata["q4_target_h"])
    centers = (
        np.array([0.03, 0.03]),
        np.array([0.03, 0.20]),
        np.array([0.20, 0.03]),
    )
    for center in centers:
        offset = centroid - center
        distance = float(np.linalg.norm(offset))
        diagonal_candidate = (
            abs(float(offset[0])) > 0.85 * radius
            and abs(float(offset[1])) > 0.85 * radius
            and radius < distance <= radius + 1.45 * h
        )
        axial_candidate = (
            min(abs(float(offset[0])), abs(float(offset[1]))) <= 0.75 * h
            and max(abs(float(offset[0])), abs(float(offset[1]))) > radius + 0.2 * h
            and radius < distance <= radius + 1.45 * h
        )
        if diagonal_candidate or axial_candidate:
            return True
    return False


def is_cap_compatibility_cell(mesh: Mesh, element: Element) -> bool:
    if not element.kind.startswith("C"):
        return False
    coords = mesh.nodes[list(element.conn)]
    centroid = np.mean(coords, axis=0)
    tol = 1.0e-9
    on_upper_diameter = (
        np.any(np.abs(coords[:, 1] - 0.20) <= tol)
        and -tol <= float(centroid[0]) <= 0.06 + tol
        and 0.17 - tol <= float(centroid[1]) <= 0.20 + tol
    )
    on_right_diameter = (
        np.any(np.abs(coords[:, 0] - 0.20) <= tol)
        and -tol <= float(centroid[1]) <= 0.06 + tol
        and 0.17 - tol <= float(centroid[0]) <= 0.20 + tol
    )
    return bool(on_upper_diameter or on_right_diameter)


def draw_stress_levels(
    stored: dict[tuple[str, str], tuple[Mesh, np.ndarray]],
    material: PlaneStressMaterial,
    stem: Path,
) -> None:
    mode = MODES[-1]
    names = ("coarse", "medium", "fine")
    values = [
        element_value(mesh, element, displacement, material)
        for mesh, displacement in (stored[(mode.key, name)] for name in names)
        for element in mesh.elements
    ]
    vmin = float(min(values))
    vmax = float(np.percentile(values, 96.0))
    fig, axes = plt.subplots(1, len(names), figsize=(12.4, 4.2), constrained_layout=True)
    collection = None
    for ax, name in zip(axes, names):
        mesh, displacement = stored[(mode.key, name)]
        patches = [MplPolygon(element_polygon(mesh, element), closed=True) for element in mesh.elements]
        colors = [element_value(mesh, element, displacement, material) for element in mesh.elements]
        collection = PatchCollection(patches, cmap="viridis", edgecolor="#444444", linewidth=0.08)
        collection.set_array(np.asarray(colors, dtype=float))
        collection.set_clim(vmin, vmax)
        ax.add_collection(collection)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-0.01, 0.24)
        ax.set_ylim(-0.01, 0.24)
        ax.set_title(f"{mode.label}, {name}", fontsize=9)
    assert collection is not None
    cbar = fig.colorbar(collection, ax=axes, shrink=0.84)
    cbar.set_label(r"$\sigma_\mathrm{vm}$")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_convergence(rows: list[dict[str, float | int | str]], stem: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.5), constrained_layout=True)
    metrics = (
        ("err_strain_energy_ref", r"$e_U$"),
        ("err_point_p_von_mises_ref", r"$e_{\sigma_\mathrm{vm}(P)}$"),
    )
    for ax, (metric, ylabel) in zip(axes, metrics):
        for mode, marker, color in zip(MODES, ("o", "s"), ("#2563eb", "#c2410c")):
            selected = [row for row in rows if row["mesh_mode"] == mode.key and row["level"] != "reference"]
            x = np.asarray([float(row["dofs"]) for row in selected])
            y = np.asarray([float(row[metric]) for row in selected])
            ax.loglog(x, y, marker=marker, color=color, label=mode.label)
        ax.set_xlabel("DOF")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", color="#d7d7d7", linewidth=0.45)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def format_console_row(row: dict[str, float | int | str]) -> dict[str, float | int | str]:
    return {
        "level": row["level"],
        "mesh": row["mesh_mode"],
        "N": row["N"],
        "dofs": row["dofs"],
        "q4": row["q4_elements"],
        "cut": row["cut_cell_elements"],
        "c5": row["cut_cell5_elements"],
        "as6": row["annular_sector6_elements"],
        "q4_aspect": row["q4_max_aspect"],
        "q4_area_cv": row["q4_area_cv"],
        "energy": row["strain_energy"],
        "sigmaP": row["point_p_von_mises"],
    }


if __name__ == "__main__":
    main()
