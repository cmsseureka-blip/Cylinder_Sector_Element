# Revision report: formulation-story revision

## 1. New section structure

The main formulation section now follows the requested formulation-paper order:

1. Circular sector geometry
2. Trigonometric angular interpolation
3. Exact circular coordinate reproduction
4. Affine completeness
5. Six-node sector prototype
6. Twelve-node solid extension
7. Jacobian and strain-displacement matrix
8. Stiffness matrix and pressure loading
9. Scope and limitations

The optional homothetic elliptic-sector extension was moved from Section 2 to Appendix D so the main formulation ends with scope and limitations.

## 2. Figure mapping

| Old figure role | New figure role |
| --- | --- |
| Natural-domain/physical-sector geometry | Kept as Fig. 1: geometry definition |
| Angular basis object plot | Replaced by Fig. 2: coordinate reproduction mechanism |
| Coordinate reproduction comparison | Upgraded into Fig. 2 with linear/quadratic/trigonometric mechanism panels |
| Representative shape-function contour | Removed from main manuscript |
| Affine completeness visual diagnostic | Upgraded into Fig. 4: patch consistency recovery |
| Two-panel solid node layout | Reworked as Fig. 5: natural factors -> tensor product -> physical sector |
| Lame three separate panels | Replaced in manuscript by one integrated three-panel plot |
| Finite-length/pressure-patch plots | Kept, with conclusion annotations added |

## 3. Figures removed from main text

- The representative shape-function contour was removed from the manuscript body because it explains an object but not the scientific mechanism.
- The angular-basis-only figure is still generated as an output asset, but it is no longer part of the main formulation sequence.

## 4. Figures added

- `coordinate_to_affine_flow`: a new flow diagram showing the path from reproducing `1`, `cos(theta)`, and `sin(theta)` to reproducing `x`, `y`, and `z`, then to affine completeness and patch consistency.
- Updated `angular_coordinate_reproduction_comparison`: three panels now communicate `linear = fail`, `quadratic = improves`, and `trig = exact`.
- Updated `trig_solid_element_3d`: now shows natural factors, tensor-product construction, and physical sector mapping.

## 5. Why the new figures improve the scientific narrative

- Fig. 2 makes the central failure mechanism visible: polynomial angular interpolation cannot reproduce the circular coordinate functions.
- Fig. 3 turns the key equations into a logic diagram: coordinate reproduction implies affine completeness.
- Fig. 4 visually explains why the diagnostic table matters by showing finite strain leakage for the low-order baseline and round-off-level recovery for trig12.
- Fig. 5 teaches the construction of the element rather than merely showing its final node positions.
- The benchmark figures now include annotations that state the interpretation directly, reducing the burden on the reader.

## 6. Equations moved

- The coordinate reproduction and affine-completeness equations are now separated.
- The affine-completeness result formerly embedded under the solid extension is now a dedicated subsection.
- Elliptic extension equations were moved to Appendix D.

## 7. Remaining weaknesses relative to Kim & Lee (2018) and Ko, Lee & Bathe (2017)

- The paper is still specialized to circular and annular sector domains, whereas the reference formulation papers target broader element technology.
- The current examples remain mainly cylindrical stress-analysis examples, so the scope should stay deliberately constrained.
- The optional elliptic extension is diagnostic rather than a full stress-analysis validation for general elliptic domains.
- The benchmark curves should continue to be described as observed assessment trends, not theoretical optimal convergence-rate proofs.
