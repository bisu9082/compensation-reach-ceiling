#!/usr/bin/env bash
# Reproduces every ledger in facts/ and every figure in figs/ from data/raw/.
set -e
cd "$(dirname "$0")/analysis"
for s in 01_model 11_uk_ceiling nhs 12_three_rulesets cross 13_sobol 14_plume 15_crc_vs_rho \
         16_dose_gate 17_rho_sobol 18_tab5_allgates; do
  echo "== $s"; python3 "$s.py"
done
cd figures
for s in fig1 fig234 fig4ga; do echo "== $s"; python3 "$s.py"; done
