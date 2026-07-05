# DS4/AS6 Trigonometric Sector Element Code

This repository contains a small Python finite element code used to develop and
test the DS4/AS6 trigonometric sector-element formulation for two-dimensional
circular domains.

The public entry point is intentionally simple and input-file driven, similar to
small educational FEM codes:

```powershell
py -m pip install -e .
py examples\run_public_as6_lame.py --input inputs\public_as6_lame_quarter_annulus.txt
```

The run writes a text summary, nodal CSV, element CSV, mesh/deformed figures,
displacement-component plots, displacement-magnitude plot, and von Mises stress
plot under `output/public_as6_lame/`.

## What Is Included

- `DS4`: four-node trigonometric disk-sector element for center-containing
  circular sectors.
- `AS6`: six-node trigonometric annular-sector element for nonzero inner-radius
  sectors.
- `curved4`: exact circular four-node sector mapping used as an ablation case.
- `Q4`: straight-sided chordal quadrilateral comparison mesh.
- Plane-stress assembly, Dirichlet solution, pressure load conversion, and basic
  post-processing.

## Public Files

- `inputs/public_as6_lame_quarter_annulus.txt`
  - Main editable input file.
- `examples/run_public_as6_lame.py`
  - Input-driven tutorial driver.
- `docs/code_usage.md`
  - Usage notes and code-to-paper equation map.
- `src/plate_element/`
  - Reusable library implementation.

## Paper Equation Map

The source comments refer to LaTeX labels in the manuscript, for example:

- `eq:trig_angular_basis`
- `eq:ds4_shape_functions`
- `eq:as6_shape_product`
- `eq:trig_plate_Bi_matrix`
- `eq:plane_stress_C`
- `eq:trig_plate_stiffness`

See `docs/code_usage.md` for the full mapping between paper equations and code
functions.

## Minimal API Example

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

prescribed = {}
for node_id, (x, y) in enumerate(mesh.nodes):
    if abs(x) < 1.0e-10:
        prescribed[2 * node_id] = 0.0
    if abs(y) < 1.0e-10:
        prescribed[2 * node_id + 1] = 0.0

result = solve_dirichlet(K, f, prescribed)
```

## Development Checks

```powershell
py -m unittest discover -s tests
py examples\run_public_as6_lame.py --input inputs\public_as6_lame_quarter_annulus.txt
```

Many scripts under `examples/` are research or manuscript-generation scripts.
For new users, start with `examples/run_public_as6_lame.py` and
`docs/code_usage.md`.
