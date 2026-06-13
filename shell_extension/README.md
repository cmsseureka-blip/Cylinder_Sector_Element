# Shell Extension Prototype

This folder keeps the shell work separate from the main `plate_element` package while
the formulation is still experimental.

Implemented first:

- 6-node trigonometric annular sector mid-surface element.
- Reissner-Mindlin flat-shell kinematics with 5 DOF per node:
  `[u, v, w, beta_x, beta_y]`.
- Membrane, bending, projected-stabilized transverse-shear stiffness, and an
  experimental MITC-style covariant shear tying option via
  `shear_treatment="mitc"`.
- Exact curved annular sector geometry inherited from the existing trig sector basis.
- Standalone shell mesh factory, stiffness assembly, uniform/variable pressure load, and element results.
- Straight-edged Q4 flat-shell ablation using the same 5-DOF kinematics and
  projected-stabilized shear treatment for annular benchmark comparison.
- Plate-oriented examples:
  locking comparison, stabilization sensitivity, patch diagnostics, annular mesh
  convergence, trig-vs-Q4 ablation, sector pressure resultants, quarter/full
  annulus consistency, and harmonic full-annulus pressure.
- Shell-formulation examples:
  prescribed Kirchhoff bending field, curved sector cantilever edge loading,
  sector-opening compliance sweep, and refined-reference bending convergence.
- Additional plate load-resolution checks:
  full-annulus radial pressure band and harmonic mode-resolution sweep.

The current element assumes a flat annular sector mid-surface with global
`[u, v, w]` kinematics. Standard curved-shell benchmarks such as Scordelis-Lo
roof, pinched cylinder, and hemispherical shell should wait for a true curved
shell/director formulation; they are not used as validation examples for this
prototype.

The pinched thin cylinder and hemispherical shell are now documented as the
next curved-shell benchmark targets rather than solved examples. Their setup
figures live in `output/shell_extension/curved_shell_benchmark_setups`:

- `pinched_cylinder_setup.png`: opposed radial point loads at mid-span with
  rigid diaphragm end conditions.
- `hemisphere_setup.png`: hemisphere with an 18 degree top cut-out, free edges,
  and alternating self-equilibrating radial point loads.

These two problems should be run only after adding a true 3D midsurface
mapping, local directors, covariant shell strains, and curved-shell MITC tying.

The trig-vs-Q4 ablation should be read carefully. The trigonometric element has
lower error at matching radial/angular division counts, but it also has more
degrees of freedom. At comparable total DOF the straight Q4 shell is competitive
and can be more efficient, so the current result supports geometry fitting
rather than a blanket performance claim.

The most shell-specific examples are the Kirchhoff bending-field residual,
locking/thickness sensitivity, and sector-cantilever bending convergence. The
radial pressure band and harmonic pressure cases are useful, but they mainly
check annular load resolution and periodic/full-annulus behavior.

The current thin annular plate comparison on the fixed `8 x 32` mesh gives
relative outer-deflection errors of about `6.805e-01` for full shear integration,
`1.056e-02` for projected-stabilized shear, and `3.868e-03` for the MITC-style
covariant tying. The MITC-style treatment is promising, but it is still a first
annular tying rule rather than a finished general shell MITC formulation.

Setup figures are generated for the main condition-heavy examples:
`kirchhoff_bending_field_setup.png`, `sector_cantilever_setup.png`,
`radial_band_pressure_setup.png`, and `harmonic_mode_resolution_setup.png`.

Useful commands from the repository root:

```powershell
py -m unittest discover -s shell_extension/tests
py shell_extension/examples/annular_sector_shell_demo.py
py shell_extension/examples/run_shell_patch_and_benchmarks.py
py shell_extension/examples/run_specialized_annular_examples.py
py shell_extension/examples/plot_curved_shell_benchmark_setups.py
```

The paper draft in `paper/shell_extension_draft.tex` consumes the generated
tables and figures from `output/shell_extension` and
`output/shell_extension/specialized_annular_examples`.

This is intentionally a mid-surface shell/plate starting point. The next natural
extension is to formalize the MITC-style tying rule, then move toward a
cylindrical or general curved-shell surface with local directors.
