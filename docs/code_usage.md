# Code Usage Guide

This repository contains the reference implementation used for the DS4/AS6
trigonometric sector-element paper.

The public-facing workflow is intentionally small:

1. Edit an input file under `inputs/`.
2. Run one tutorial driver under `examples/`.
3. Inspect CSV, text, and PNG outputs under `output/`.

## Quick Start

```powershell
py -m pip install -e .
py examples\run_public_as6_lame.py --input inputs\public_as6_lame_quarter_annulus.txt
```

The default run writes:

- `output/public_as6_lame/as6_lame_quarter_annulus_summary.txt`
- `output/public_as6_lame/as6_lame_quarter_annulus_nodes.csv`
- `output/public_as6_lame/as6_lame_quarter_annulus_elements.csv`
- `output/public_as6_lame/as6_lame_quarter_annulus_mesh.png`
- `output/public_as6_lame/as6_lame_quarter_annulus_deformed.png`
- `output/public_as6_lame/as6_lame_quarter_annulus_ux.png`
- `output/public_as6_lame/as6_lame_quarter_annulus_uy.png`
- `output/public_as6_lame/as6_lame_quarter_annulus_u_magnitude.png`
- `output/public_as6_lame/as6_lame_quarter_annulus_von_mises.png`

## Input File Format

The public tutorial input is a simple `key = value` text file:

```text
element = AS6
inner_radius = 0.5
outer_radius = 1.0
theta_start_deg = 0.0
theta_end_deg = 90.0
radial_divisions = 2
angular_divisions = 2
young_modulus = 210.0e9
poisson_ratio = 0.30
thickness = 1.0
inner_pressure = 1.0e6
```

Supported `element` values are:

- `AS6`: six-node trigonometric annular-sector element.
- `curved4`: four-node exact circular-sector mapping with ordinary bilinear interpolation.
- `Q4`: straight-sided chordal quadrilateral comparison mesh.

## Paper Equation Map

The code comments use LaTeX labels rather than printed equation numbers, because
equation numbers can change during manuscript editing.

| Paper item | Code |
|---|---|
| `eq:trig_angular_basis` | `src/plate_element/sector.py::trig_angular_shape_functions` |
| `eq:ds4_shape_functions` | `src/plate_element/sector.py::disk_sector_trig_shape_functions` |
| `eq:as6_shape_product` | `src/plate_element/sector.py::annular_sector_trig_shape_functions` |
| `eq:six_node_2d_ordering` | `src/plate_element/mesh.py::annular_sector_trig_mesh` |
| `eq:trig_plate_Bi_matrix` | `disk_sector_trig_B_matrix`, `annular_sector_trig_B_matrix` |
| `eq:plane_stress_C` | `src/plate_element/material.py::plane_stress_matrix` |
| `eq:trig_plate_stiffness` | `disk_sector_trig_stiffness`, `annular_sector_trig_stiffness` |
| `eq:lame_2d_stress` | `src/plate_element/benchmarks.py::lame_plane_stress_stress` |
| `eq:lame_2d_plane_stress_displacement` | `src/plate_element/benchmarks.py::lame_plane_stress_displacement` |

## Minimal Python API

```python
from plate_element import (
    PlaneStressMaterial,
    annular_sector_trig_mesh,
    assemble_stiffness,
    inner_circular_pressure_load_2d,
    solve_dirichlet,
)

mesh = annular_sector_trig_mesh(
    inner_radius=0.5,
    outer_radius=1.0,
    radial_divisions=2,
    angular_divisions=2,
    theta_start=0.0,
    theta_end=1.5707963267948966,
)
material = PlaneStressMaterial(210.0e9, 0.30)
K = assemble_stiffness(mesh, material.D, thickness=1.0)
f = inner_circular_pressure_load_2d(mesh, pressure=1.0e6, thickness=1.0)
```

Boundary conditions are applied by prescribing global displacement DOFs and then
calling `solve_dirichlet`.

## Repository Layout

- `src/plate_element/`: reusable FEM library.
- `inputs/`: public text inputs and generated node/connectivity decks.
- `examples/run_public_as6_lame.py`: clean input-driven example for new users.
- `examples/`: research and paper-generation scripts.
- `paper/`: manuscript sources.
- `output/`: generated results; safe to regenerate.

## Notes for Users

- The DS4/AS6 elements are small-strain, plane-stress elements for circular or
  annular-sector geometries.
- The AS6 interpolation is not intended as a general distorted quadrilateral.
- Use `Q4` in the input file when a straight-sided comparison is needed.
- Use `AS6` when exact circular-boundary representation and coordinate
  reproduction are the target.
