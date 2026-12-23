"""Separate-account illustration with published anthrax-2001 figures (USD, nominal as reported)."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
decon_total = 320e6      # Schmitt & Zacchia (2012): all decontamination incl. sampling, relocation
capitol_epa = 27e6       # GAO-03-686: EPA spending on Capitol Hill site (a component of the above)
medical = 177e6          # Zacchia & Schmitt (2019): total medical spending
naive = decon_total + capitol_epa + medical
correct = decon_total + medical
f = dict(decon_total=decon_total, capitol_epa=capitol_epa, medical=medical, naive_sum=naive,
         separated_sum=correct, double_count=naive - correct, double_count_share=(naive - correct) / correct,
         capitol_share_of_decon=capitol_epa / decon_total,
         decon_to_medical_ratio=decon_total / medical)
f.update({k + '_musd': v / 1e6 for k, v in list(f.items()) if k in ('decon_total', 'capitol_epa', 'medical', 'naive_sum', 'separated_sum', 'double_count')})
json.dump(f, open(ROOT / 'facts/facts_accounts.json', 'w'), indent=1); print(f)
