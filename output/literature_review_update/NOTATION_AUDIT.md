# Notation Audit

Scope: check whether the manuscript notation is acceptable for a Bathe/CMSS-style finite element paper.

## Overall Assessment

The current notation is acceptable for a displacement-based finite element manuscript in the Bathe/CMSS tradition.

The main convention is now stated explicitly in `paper/formulation.tex`:

- bold lowercase symbols: vectors, e.g. `\mathbf{x}`, `\mathbf{u}`, `\mathbf{q}`;
- bold uppercase symbols: matrices, e.g. `\mathbf{J}`, `\mathbf{B}`, `\mathbf{D}`, `\mathbf{K}_e`;
- `subscript e`: element-level quantities;
- `N_i`: shape functions;
- natural coordinates: `(r,s,t)` over `[0,1]^3`;
- physical cylindrical coordinates: `(R,\theta,z)`;
- physical inner/outer radii: `R_i`, `R_o`;
- `\boldsymbol{\varepsilon}`, `\boldsymbol{\sigma}`: strain and stress vectors;
- engineering shear strains are used.

## Style Choices

- Natural coordinates are written as `(r,s,t)` over `[0,1]^3`, following a common Bathe-style finite element notation. The physical cylindrical radius is written as `R`, so the natural coordinate `r` and the physical radius remain distinct.
- The element nodal displacement vector is written as `\mathbf{d}_e`. Some Bathe texts use global nodal displacement vectors such as `\mathbf{U}`; however, `\mathbf{d}_e` is common and clear for an element-level displacement vector.
- The constitutive matrix is denoted by `\mathbf{D}`. Some texts use `\mathbf{C}`, but `\mathbf{D}` is standard in many displacement-based FEM papers and is already used consistently.

## Edits Made

- Added an explicit notation convention paragraph to `paper/formulation.tex`.
- Changed the physical radius notation from lowercase `r` to uppercase `R`, including `R_i`, `R_o`, `R(r)`, `\sigma_R`, and `u_R`.
- Changed the natural-coordinate notation from `(\rho,\eta,\zeta)` to `(r,s,t)` in the formulation sections.
- Added the stress vector ordering:
  `[\sigma_{xx}, \sigma_{yy}, \sigma_{zz}, \tau_{xy}, \tau_{yz}, \tau_{zx}]^T`.
- Changed the 2D strain vector notation from `\varepsilon_x, \varepsilon_y` to `\varepsilon_{xx}, \varepsilon_{yy}` in `paper/plate2d_formulation.tex`.

## Remaining Caution

The notation is suitable, but the formulation itself remains deliberately non-MITC, non-EAS, non-enriched, and non-shell. The notation should therefore not be changed to imply assumed-strain or shell kinematics.
