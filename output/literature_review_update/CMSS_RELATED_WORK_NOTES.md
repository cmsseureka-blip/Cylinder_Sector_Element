# CMSS/KAIST Related-Work Notes

Manuscript: *A Low-Order Geometry-Fitted Cylindrical-Coordinate Solid Sector Formulation for Constrained Thick-Cylinder Stress Analysis*

## Access Notes

- The requested CMSS publication page, `http://cmss.kaist.ac.kr/bbs/content.php?ct_id=4&cate_id=40`, was attempted first but was not available during this update.
- Bibliographic metadata were cross-checked using KAIST Pure, ScienceDirect metadata/search results, KOASAS snippets, and publicly indexed paper/PDF records.
- The CMSS web page itself is not cited in the manuscript. Journal papers are used as scholarly references.

## A. Low-Order Solid Elements and Assumed-Strain/MITC Formulations

### Already in bibliography

- Ko, Y., Lee, P. S., and Bathe, K. J. (2017), "A new 4-node MITC element for analysis of two-dimensional solids and its formulation in a shell element," *Computers and Structures*, 192, 34--49. DOI: 10.1016/j.compstruc.2017.07.003.
  - Manuscript role: shows that low-order solid elements can be improved by MITC/assumed-strain ideas.

### Added in this update

- Choi, H. G., and Lee, P. S. (2023), "Towards improving the 2D-MITC4 element for analysis of plane stress and strain problems," *Computers and Structures*, 275, 106933. DOI: 10.1016/j.compstruc.2022.106933.
  - Verification source: KAIST Pure and ScienceDirect/PII search metadata.
  - Manuscript role: supports the point that MITC low-order solid formulations can be further improved using assumed-strain simplification and geometry-dependent Gauss integration.

## B. Solid-Shell Elements

### Already in bibliography

- Ko, Y., and Lee, P. S. (2017), "A 6-node triangular solid-shell element for linear and nonlinear analysis," *International Journal for Numerical Methods in Engineering*, 111, 1203--1230. DOI: 10.1002/nme.5498.
  - Manuscript role: distinguishes the present translational solid sector from solid-shell formulations designed for shell-like kinematics and bending behavior.

## C. MITC Shell and Shell Benchmark Developments

### Added in this update

- Lee, Y., Yoon, K., and Lee, P. S. (2012), "Improving the MITC3 shell finite element by using the Hellinger--Reissner principle," *Computers and Structures*, 110--111, 93--106. DOI: 10.1016/j.compstruc.2012.07.004.
  - Verification source: ScienceDirect metadata.
  - Manuscript role: supports the statement that shell benchmark performance requires special strain interpolation or mixed principles.

- Ko, Y., Lee, P. S., and Bathe, K. J. (2017), "A new MITC4+ shell element," *Computers and Structures*, 182, 404--418. DOI: 10.1016/j.compstruc.2016.11.004.
  - Verification source: ScienceDirect metadata and publicly indexed MIT/KJB PDF.
  - Manuscript role: supports the distinction between the present geometry-fitted solid sector and MITC shell elements that alleviate membrane/shear locking.

- Jeon, H. M., Lee, P. S., and Bathe, K. J. (2014), "The MITC3 shell finite element enriched by interpolation covers," *Computers and Structures*, 134, 128--142. DOI: 10.1016/j.compstruc.2013.12.003.
  - Verification source: ScienceDirect/search metadata.
  - Manuscript role: connects shell benchmark behavior to enrichment and MITC shell development.

- Jun, H., Yoon, K., Lee, P. S., and Bathe, K. J. (2018), "The MITC3+ shell element enriched in membrane displacements by interpolation covers," *Computer Methods in Applied Mechanics and Engineering*, 337, 458--480. DOI: 10.1016/j.cma.2018.04.007.
  - Verification source: indexed MIT/KJB PDF and ScienceDirect metadata.
  - Note: the prompt listed "H. M. Jeon" for this paper, but the verified indexed PDF/metadata show the first author as Hyungmin Jun.
  - Manuscript role: supports the point that shell-like behavior often requires enriched interpolation or assumed-strain treatment.

## D. Enriched Finite Elements / Interpolation Covers

### Already in bibliography

- Kim, S., and Lee, P. S. (2018), "A new enriched 4-node 2D solid finite element free from the linear dependence problem," *Computers and Structures*, 202, 25--43. DOI: 10.1016/j.compstruc.2018.03.001.
  - Manuscript role: distinguishes interpolation-cover/enriched solid elements from the present low-order geometry-fitted formulation.

- Kim, S., and Lee, P. S. (2019), "New enriched 3D solid finite elements: 8-node hexahedral, 6-node prismatic, and 5-node pyramidal elements," *Computers and Structures*, 216, 40--63. DOI: 10.1016/j.compstruc.2018.12.002.
  - Manuscript role: distinguishes enriched 3D solid elements from the present formulation, which keeps standard nodal displacement interpolation.

## E. Beam/Shell Asymptotic and Benchmark Interpretation

### Added in this update

- Lee, P. S., and Bathe, K. J. (2002), "On the asymptotic behavior of shell structures and the evaluation in finite element solutions," *Computers and Structures*, 80(3--4), 235--255. DOI: 10.1016/S0045-7949(02)00009-3.
  - Verification source: KAIST Pure and indexed bibliographic records.
  - Manuscript role: supports the discussion that shell benchmarks such as Scordelis--Lo and pinched cylinder probe shell asymptotic behavior, which differs from constrained thick-cylinder stress analysis.

## F. Exact Geometry / Curved Geometry Outside CMSS

### Already in bibliography and retained

- Ergatoudis, Irons, and Zienkiewicz (1968), curved isoparametric elements.
- Hughes, Cottrell, and Bazilevs (2005), isogeometric analysis.
- Sevilla, Fernandez-Mendez, and Huerta (2008), NEFEM.
- Olson and Lindberg (1970), annular/circular sector finite elements.
- Houmat (2004), three-dimensional hierarchical annular sector finite elements.

Manuscript role: these references remain necessary because the proposed formulation is primarily geometry-fitted rather than MITC, enriched, or shell-based.

## Positioning Used in Manuscript

- The present work is complementary to CMSS/KAIST MITC, solid-shell, shell, and enriched finite element developments.
- The contribution is not a richer displacement approximation, locking-free strain interpolation, or shell kinematics.
- The contribution is a cylindrical-coordinate geometry mapping for annular/cylindrical solid sectors, with exact circular geometry and consistent radial pressure loading.
- The limitations observed in rigid-rotation, constant-strain, curved-beam, and shell-type feasibility checks motivate the restricted scope.

## References Not Added

- Conference/thesis records related to improved 2D-MITC4 were not added because the journal version by Choi and Lee (2023) provides the verified archival reference.
- Shell nonlinear extension papers were not added unless directly needed for the present introduction/discussion.
