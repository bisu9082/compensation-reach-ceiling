# Number ledger

Each claim in the manuscript, the file that holds its value, and the script that produced it.

| Manuscript location | Claim | Ledger | Script |
|---|---|---|---|
| Abstract, 5.1, 7 | ceilings span 0.006 to 1.000 | `facts/facts_three_rulesets.json` | 12 |
| 5.1, Table 3 | ceilings for four gates, six incidents | `facts/facts_three_rulesets.json` | 12 |
| 5.1 | where each gate loses need, by stratum | `facts/facts_three_rulesets.json` (`by_stratum`) | 12 |
| 5.1 | Japanese reconciliation, 299,790 against 299,080 | `data/sources.md` (NPA2011) and 12 | 12 |
| 5.2 | total-order indices, by incident and gate | `facts/facts_sobol.json` | 13 |
| 5.2 | Goiania measurement gate, 0.806 / 0.872 / 0.926 | `facts/facts_dose_gate.json` | 16 |
| 5.2 | polonium gates at treatment, reporting level, 1 mSv, 6 mSv | `facts/facts_dose_gate.json` | 16 |
| 5.2 | decomposition over release scenarios, 0.974 / 0.930 / 0.769 | `facts/facts_rho_sobol.json` | 17 |
| 5.3 | crossing probabilities, Korea and the UK tariff gate against Japan | `facts/facts_crossing.json` | 12 |
| 5.3 | observed exposure ratios, 1.6 to 753 | `facts/facts_crc_rho.json` (`observed`) | 15 |
| 5.3 | the indicator as a response to the exposure ratio | `facts/facts_crc_rho.json` (`curves`) | 15 |
| 6.1, 6.4 | United Kingdom ceiling on residual need | `facts/facts_uk_nhs.json` | `nhs.py` |
| 6.2 | interaction share, 7 to 47 per cent | `facts/facts_sobol.json` (`sum_S1`) | 13 |
| 6.5 | pass share of 70 per cent for exposed strata | `facts/facts_tab5_allgates.json` | 18 |
| Table 3 | all four gates under every variation | `facts/facts_tab5_allgates.json` | 18 |
| Figure 1 | ceilings and need shares | `facts/facts_three_rulesets.json` | `figures/fig1.py` |
| Figure 2 | duration thresholds, Japanese adjudication | `facts/facts_three_rulesets.json`, `data/sources.md` | `figures/fig234.py` |
| Figure 3 | Sobol indices, mental-health route against measurement share | `facts/facts_sobol.json`, `facts/facts_dose_gate.json` | `figures/fig234.py` |
| Figure 4 | plume geometry, amplification, response curve | `facts/facts_crc_rho.json` | `figures/fig234.py`, `fig4ga.py` |

## Not in the manuscript

The comparison of scheme designs at equal outlay sits in `design_comparison/`. It was removed from
the manuscript because it is a question about scheme design rather than about measurement, and
because between 7 and 47 per cent of its variance sits in interactions between parameters, which
makes it a conditional result.
