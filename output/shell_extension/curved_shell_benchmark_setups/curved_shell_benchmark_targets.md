# Curved-shell benchmark targets

These figures document future curved-shell acceptance tests. They are not
validation results for the present flat annular-sector shell prototype.

## Thin pinched cylinder

- Typical setup: cylindrical shell with rigid diaphragm ends and two opposed
  radial point loads at mid-span.
- Common benchmark data: L = 600, R = 300, h = 3, E = 3.0e6, nu = 0.3,
  P = 1.
- Common load-point displacement target: about 1.825e-5 in the usual unit
  convention.
- What it should test here: curved membrane-bending coupling, concentrated
  load handling, and thin-shell locking behavior.

## Hemispherical shell

- Typical setup: spherical hemisphere with an 18 degree top cut-out, free top
  and equatorial edges, and four self-equilibrating alternating radial point
  loads.
- Common benchmark data: R = 10, h = 0.04, E = 6.825e7, nu = 0.3, P = 1.
- Common MITC16-normalized load-point displacement target: about 0.09355.
- What it should test here: doubly curved geometry, inextensional bending,
  free-edge behavior, and covariant assumed-strain robustness.

A true curved-shell formulation should be implemented before these are solved:
3D midsurface mapping, local directors, covariant membrane/bending/shear
strains, curved-shell MITC tying, and boundary/load definitions in physical
directions.
