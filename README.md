# Replication package: Bounding the Reach of Public Compensation Schemes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25570525.svg)](https://doi.org/10.5281/zenodo.25570525)

Replication code and data for *Bounding the Reach of Public Compensation Schemes: A Pre-Event
Indicator for Chemical, Biological and Radiological Incidents*, by Janghyeon Cha and Ku Kang.

The indicator defined in the article, the Compensation Reach Ceiling, is the share of documented
need that a scheme's qualifying conditions admit to any payment. It bounds coverage above for any
increase in payment levels, so no schedule of amounts can carry a scheme past it.


Every number, table and figure in the manuscript is produced by the scripts here from the data in
`data/`. Nothing is entered by hand.

## Layout

| Path | Contents |
|---|---|
| `data/raw/incident_strata.csv` | persons by incident and stratum, transcribed from public sources |
| `data/raw/sources.md` | the source behind every count in that file, incident by incident |
| `run_all.sh` | runs everything in order |
| `analysis/01_model.py` | the gate-replay and need model |
| `analysis/11_uk_ceiling.py` | the United Kingdom gate, both tests |
| `analysis/12_three_rulesets.py` | Japan's gate and the three-rule-set comparison |
| `analysis/13_sobol.py` | Saltelli design, first-order and total-order indices, bootstrap |
| `analysis/14_plume.py` | Gaussian plume, Briggs coefficients, isopleth areas |
| `analysis/15_crc_vs_rho.py` | the indicator as a response to the exposure ratio |
| `analysis/16_dose_gate.py` | gates that admit on a dose determination |
| `analysis/17_rho_sobol.py` | decomposition over release scenarios |
| `analysis/18_tab5_allgates.py` | Table 3, all four gates under every variation |
| `analysis/figures/` | figure scripts and the shared Springer-specification style |
| `facts/` | one JSON ledger per analysis, written by the script of the same number |
| `figs/` | Figures 1 to 4 and the graphical abstract, as published |
| `design_comparison/` | the comparison of scheme designs at equal outlay, reported here rather than in the manuscript |

## Reproducing

Run `./run_all.sh`, or run the scripts in the order it uses. Each reads
`data/raw/incident_strata.csv`, writes its JSON ledger into `facts/`, and prints the numbers it
produced. Paths are resolved relative to the package, so it runs from wherever it is unpacked. Seeds are fixed in the source: the model draws
use seed 20261116, the United Kingdom parameters 90210, and the Sobol design 7.

Requirements: Python 3.11 or later, numpy, pandas, scipy, matplotlib.

## Verification

Two checks were run on this package.

The manuscript was traced against the ledgers: of the 36 indicator-scale numbers in its body, 35
match a stored value to within 0.0015. The one that does not is 9.425, the number of a Brazilian
statute rather than a result.

The package was then unpacked into an empty directory, the ledgers and figures deleted, and
`run_all.sh` executed. All fourteen scripts completed, and the regenerated ledgers hold **6,473
numeric values, every one bit-identical to the shipped version**. The figures regenerate at the
same page size, 493.2 pt, which is the 174 mm the journal specification requires.

The run takes about 40 seconds on two cores.

## Scope of the plume model

`14_plume.py` computes an area ratio and the exposure ratio that follows from it. It carries no
agent, no released quantity, no toxicity parameter and no exposure duration, and it cannot produce
a casualty estimate. This is deliberate and is stated in Section 4.4 of the manuscript.

## Citing this package

Cite the article, and cite this package by the DOI of the version you used.

Cha, J., & Kang, K. (2026). *Replication package: Bounding the Reach of Public Compensation
Schemes* (v1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25570525

`10.5281/zenodo.25570524` is the concept DOI and always resolves to the most recent version.
