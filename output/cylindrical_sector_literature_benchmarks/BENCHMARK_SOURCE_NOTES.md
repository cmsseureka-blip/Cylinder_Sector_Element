# Benchmark Source Notes

These notes document the literature benchmark values used by
`examples/run_cylindrical_sector_literature_benchmarks.py`.

## Curved Cantilever Beam

- Source: MacNeal and Harder, "A proposed standard set of problems to test finite element accuracy", Finite Elements in Analysis and Design, 1985.
- Cross-checks used during preparation: Altair OptiStruct verification OS-V:0710 and NASA-CR-192816 list the same common values.
- Geometry used here: quarter circular beam, inner radius 4.12, outer radius 4.32, depth 0.10, arc angle 90 degrees.
- Material: E = 1.0e7, nu = 0.25.
- Loads: unit resultant force at the free end, distributed equally over free-end solid nodes.
- Boundary conditions: all translational DOFs fixed on the clamped end face.
- Reference quantities: in-plane UY = 0.08734, out-of-plane UZ = 0.5022.
- Implementation status: solid-discretized adaptation using the current annular sector solid meshes. Values are common published verification values, but final manuscript should cite the primary MacNeal-Harder paper.

## Pinched Cylinder with Rigid End Diaphragms

- Literature context: classical pinched cylinder shell benchmark with rigid end diaphragms.
- Cross-checks used during preparation: ENERCALC D-03 and COSMOSWorks verification documentation list L = 600, R = 300, t = 3, E = 3.0e6, nu = 0.3, P = 1, and radial displacement about 1.8248e-5.
- Geometry used here: full annular solid cylinder with midsurface radius 300, thickness 3, length 600.
- Material: E = 3.0e6, nu = 0.3.
- Loads: two opposite inward radial resultant loads, P = 1 at each loaded patch, distributed over a small outer-surface patch around mid-length.
- Boundary conditions: solid adaptation of rigid end diaphragms. At both circular ends, x and y translations are fixed so that end-section motion is axial only; one axial DOF is fixed to remove rigid axial translation.
- Published shell reference: 1.8248e-5. This is used only for context because the present model is a solid-discretized adaptation.
- Solid reference used for quantitative comparison: H20, Ntheta = 16, Nz = 16, DOF = 5616, loaded displacement = 2.770925e-06.
- H20 stability check: Ntheta = 12, Nz = 12, DOF = 3204, relative loaded-displacement difference = 4.586e-01.
- Implementation status: solid adaptation. The diaphragm condition is not a shell rotational constraint and the point load is regularized over a small solid-surface patch.

## Scordelis-Lo Roof

- Source context: classical shell obstacle-course benchmark.
- Feasibility status: not included as a production benchmark here. The current cylindrical sector solid mesh can represent an annular cylindrical roof segment, but the benchmark is thin-shell dominated and requires careful shell-type boundary/loading interpretation. A forced low-order solid version would likely be dominated by thickness locking and would be difficult to compare directly with published shell references.
