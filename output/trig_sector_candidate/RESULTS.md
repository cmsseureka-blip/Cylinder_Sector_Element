# Trigonometric Sector Candidate Results

## Formulation Implemented

- 2D candidate: `ANNULAR_SECTOR_TRIG`, 6 nodes.
- 3D candidate: `ANNULAR_SECTOR_TRIG_SOLID`, 12 nodes.
- Natural coordinates remain `[0,1]`: `(r,s)` in 2D and `(r,s,t)` in 3D.
- Angular interpolation uses three trigonometric basis functions at `s = 0, 1/2, 1`.
- The geometry and displacement interpolation share the same trigonometric shape-function space.

## Single-Element Diagnostics

| Element | DOF | zero modes | translation energy | rotation energy | patch error |
|---|---:|---:|---:|---:|---:|
| proposed8 | 24 | 3 | 2.665e-17 | 3.389e-03 | 1.955e-01 |
| trig12 | 36 | 6 | 4.017e-18 | 1.086e-17 | 1.006e-16 |
| H8 | 24 | 6 | 6.711e-18 | 3.757e-17 | 3.155e-16 |
| H20 | 60 | 6 | 4.340e-18 | 2.319e-17 | 2.491e-16 |

Interpretation: `trig12` restores the six rigid-body modes and the Cartesian constant-strain patch to numerical precision. This directly fixes the main diagnostic weakness of the original 8-node geometry-fitted formulation.

## Lame Benchmark, Angular Refinement

Setup: quarter thick cylinder, `R_i=0.5`, `R_o=1.0`, `h_z=0.25`, plane strain, 12 radial divisions, 1 axial division.

Key values:

| Ntheta | Element | DOF | eu | e_sigma_R | e_theta | e_vm |
|---:|---|---:|---:|---:|---:|---:|
| 1 | proposed8 | 156 | 1.026e-01 | 2.240e-01 | 7.107e-02 | 3.245e-02 |
| 1 | trig12 | 234 | 7.874e-04 | 2.536e-04 | 2.342e-04 | 1.597e-04 |
| 1 | H8 | 156 | 1.629e-01 | 4.229e-01 | 3.218e-01 | 3.640e-01 |
| 1 | H20 | 456 | 4.685e-03 | 1.158e-02 | 7.912e-03 | 1.033e-03 |
| 16 | proposed8 | 1326 | 3.864e-04 | 9.986e-04 | 3.835e-04 | 2.128e-04 |
| 16 | trig12 | 2574 | 7.912e-04 | 2.462e-04 | 2.351e-04 | 1.621e-04 |
| 16 | H8 | 1326 | 1.312e-03 | 2.815e-03 | 1.481e-03 | 1.944e-03 |
| 16 | H20 | 4461 | 5.645e-07 | 1.690e-03 | 4.158e-04 | 3.336e-04 |

Interpretation: `trig12` almost removes the angular discretization error in this cylindrical benchmark. With only one angular element, it already gives stress errors around `O(1e-4)`, much lower than proposed8, H8, and H20 in this setup. The displacement error plateaus near `7.9e-4` under angular refinement because the remaining error is dominated by the radial discretization.

## Radial Spot Check

Setup: same Lame benchmark, but `Ntheta=1` fixed and radial divisions varied.

Selected `trig12` values:

| radial divisions | DOF | eu | e_theta | e_vm |
|---:|---:|---:|---:|---:|
| 1 | 36 | 8.771e-02 | 7.860e-03 | 1.210e-02 |
| 4 | 90 | 7.100e-03 | 2.086e-03 | 1.522e-03 |
| 8 | 162 | 1.780e-03 | 5.327e-04 | 3.701e-04 |
| 12 | 234 | 7.874e-04 | 2.342e-04 | 1.597e-04 |
| 24 | 450 | 1.932e-04 | 5.741e-05 | 3.717e-05 |

Interpretation: the angular-refinement plateau is not a failure of the formulation. Once the angle direction is represented by the trigonometric basis, the remaining Lame error is mainly radial. Radial refinement reduces both displacement and stress errors strongly.

## Provisional Judgment

This candidate is substantially stronger than the original 8-node formulation as a paper direction:

- It preserves exact circular geometry.
- It passes rigid rotation and constant-strain patch diagnostics.
- It keeps fewer nodes than H20 for the same radial/axial division.
- It gives very strong stress accuracy for thick-cylinder benchmarks.

The main caution is that it is no longer a standard low-order polynomial element. It should be positioned as a geometry-fitted trigonometric natural-coordinate sector formulation.
