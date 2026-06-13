# Literature Benchmark Summary

## Curved beam
- in_plane:
  - proposed: DOF 300, normalized displacement 2.460941e-01, relative error 7.539e-01
  - H8: DOF 300, normalized displacement 5.494839e-01, relative error 4.505e-01
  - H20: DOF 888, normalized displacement 1.010343e+00, relative error 1.034e-02
- out_of_plane:
  - proposed: DOF 300, normalized displacement 2.595893e-01, relative error 7.404e-01
  - H8: DOF 300, normalized displacement 4.104729e-01, relative error 5.895e-01
  - H20: DOF 888, normalized displacement 9.483062e-01, relative error 5.169e-02

## Pinched cylinder
- Published shell reference used for context: 1.824800e-05.
- Fine H20 solid reference displacement: 2.770925e-06.
- H20 stability difference: 4.586e-01.
- proposed: DOF 1632, normalized to published reference 3.924397e-02, relative error to solid H20 7.416e-01
- H8: DOF 1632, normalized to published reference 4.264978e-02, relative error to solid H20 7.191e-01
- H20: DOF 5616, normalized to published reference 1.518482e-01, relative error to solid H20 0.000e+00

## Interpretation
- The curved beam and pinched cylinder are assessment benchmarks, not theoretical convergence proofs.
- H20 remains the strongest displacement reference.
- Results should be interpreted with the known rotation/patch-test limitation of the proposed formulation in mind.
