"""W1: Compensation Reach Ceiling (CRC) computed for a second rule set.

Rule set A: Korea, Anti-Terrorism Act Enforcement Rule art. 7 (five-week treatment gate).
Rule set B: United Kingdom, Criminal Injuries Compensation Scheme 2012.

UK gate, verified against the Scheme as laid before Parliament:
  para 32   : eligible for an injury payment only if the injury is described in the Annex E tariff.
  Annex E   : "Medically recognised illness or condition (excluding minor and mental injury)" is
              reached only where symptoms AND disability persist >= 13 weeks (seriously disabling)
              or >= 28 weeks (moderately disabling). Minor injury is excluded.
  Annex E   : disabling mental injury requires diagnosis or prognosis by a psychiatrist or clinical
              psychologist and >= 6 weeks; Note [2] excludes temporary mental anxiety.
  para 50   : a special expenses payment (treatment costs 52(b), special equipment 52(c),
              accommodation 52(d), care 52(e), supervision 52(f)) is made ONLY to an applicant who
              is eligible for an injury payment AND has lost earnings or earning capacity, or been
              incapacitated to a similar extent, for MORE THAN 28 weeks.
  paras 42-44: a loss of earnings payment relates to a period beginning on the first day of the
              29th week in which the applicant has no or very limited capacity for paid work.
  para 51(b): special expenses are payable only where provision is not available free of charge
              from another source (reported separately; not applied to the gate).

The need basis N is identical to the Korea run: same seed, same draw order, same SCENARIO.
Reproduction of the Korea ceiling is asserted against facts_model.json before the UK gate is added.
"""
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import json, numpy as np, pandas as pd
from pathlib import Path

REP = Path(_R)
OUT = Path(_R)/'facts'
NDRAW = 10_000
SEED = 20261116

W_KRW = 82_590_000 / 24
CAP_Y = 15_000_000 / W_KRW
CAP_T = 50_000_000 / W_KRW
WINDOW = 5

SCENARIO = {
 'death':           dict(M=(0.2,2.0), f=(0,0),      phi=(0,0),     c=(0,0),   Y=(0,0)),
 'disab_care':      dict(M=(3.0,8.0), f=(0.2,0.6),  phi=(1,1),     c=(6,12),  Y=(6,12)),
 'disab_other':     dict(M=(1.0,4.0), f=(0.1,0.4),  phi=(1,1),     c=(0,1),   Y=(3,9)),
 'injury_long':     dict(M=(0.3,2.0), f=(0.05,0.2), phi=(0.3,0.8), c=(0,0),   Y=(1,3),   T_hi=(3,5)),
 'contam_internal': dict(M=(0.5,2.0), f=(0.1,0.3),  phi=(1,1),     c=(0,0),   Y=(1,3)),
 'injury_short':    dict(M=(0.02,0.2),f=(0.02,0.1), phi=(0.1,0.6), c=(0,0),   Y=(0,0.5)),
 'contam_external': dict(M=(0.005,0.05),f=(0.01,0.05),phi=(0.05,0.3),c=(0,0), Y=(0,0.1)),
 'contam_clothing': dict(M=(0.005,0.05),f=(0.01,0.05),phi=(0.05,0.3),c=(0,0), Y=(0,0.1)),
 'exposed_pep':     dict(M=(0.01,0.1), f=(0.01,0.05),phi=(0.1,0.5), c=(0,0),   Y=(0,0.25)),
 'exposed_monitored':dict(M=(0.01,0.1),f=(0.01,0.05),phi=(0.1,0.5), c=(0,0),   Y=(0,0.25)),
}
CONSOL = {'death': (24, 48), 'disab_care': (32, 40), 'disab_other': (4, 28)}
DESIGN = dict(tau=(0.4,0.9), tau_reg=(0.5,1.0), a=(0.02,0.3), r=(0.005,0.05), delta=(0.0,0.15),
              eps=(0.0,0.2), iota=(0.0,0.3), eta=(0.5,0.8), c_out=(0.02,0.2),
              pi_inj=(0.3,0.9), pi_exp=(0.0,0.3))
PM = (0.0, 0.2)
P5_PRIOR = {'boston': (10/69, 1.0), 'tokyo': (0.6,1.0), 'anthrax': (0.6,1.0),
            'goiania': (0.6,1.0), 'salisbury': (0.6,1.0)}
H_SET = np.array([1, 5, 10, 20])
EXPOSED = ('exposed_pep','exposed_monitored','contam_external','contam_clothing','contam_internal')

# ---- UK scenario ranges (stated scenario assumptions, not estimates) --------
# theta13: of the longer-treatment stratum, the share whose symptoms AND disability persist >= 13
#          weeks, as a fraction of the share treated >= 5 weeks (p5). theta13 <= 1 by construction.
# theta28: of those, the share persisting >= 28 weeks (the moderately-disabling tariff threshold).
# lam    : disabling mental injury >= 6 weeks confirmed by a psychiatrist or clinical psychologist,
#          as a fraction of Korea's mental-health pass share pm. UK adds a disability test and a
#          specialist-confirmation requirement that Korea's treatment-duration test does not have.
# g28_*  : conditional share of tariff-passers also meeting para 50's >28-week incapacity test.
UK = dict(theta13=(0.2,0.8), theta28=(0.3,0.9), lam=(0.3,1.0),
          g28_disab_other=(0.6,1.0), g28_mental=(0.0,0.2))

rng = np.random.default_rng(SEED)
def U(lo, hi, n): return rng.uniform(lo, hi, n)

def draw_globals(n):
    g = {k: U(*v, n) for k, v in DESIGN.items()}
    g['H'] = rng.choice(H_SET, n)
    g['inclusive_pep'] = rng.random(n) < 0.5
    g['pm'] = U(*PM, n)
    return g

def reach_kr(stratum, p5, inclusive, pm):
    """Korea: consolation strata pass automatically; otherwise >=5 weeks of treatment."""
    if stratum in ('death','disab_care','disab_other'): return np.ones_like(p5)
    if stratum == 'injury_long': return p5 + (1 - p5) * pm
    if stratum in ('exposed_pep','contam_internal'): return np.where(inclusive, 1.0, pm)
    return pm * np.ones_like(p5)

def reach_uk(stratum, p5, u):
    """UK: (tariff_gate, health_cost_gate). health_cost_gate = tariff AND para-50 >28-week test."""
    pm_uk = u['lam'] * u['pm']
    p13 = u['theta13'] * p5
    if stratum == 'death':
        # bereavement payment to a qualifying relative (paras 59-66); no special expenses arise
        # because this stratum's need is acute medical only.
        return np.ones_like(p5), np.ones_like(p5)
    if stratum == 'disab_care':
        return np.ones_like(p5), np.ones_like(p5)
    if stratum == 'disab_other':
        return np.ones_like(p5), u['g28_disab_other']
    if stratum == 'injury_long':
        # tariff route: medically recognised illness/condition (>=13 wk), else disabling mental
        # injury (>=6 wk, specialist-confirmed).
        t = p13 + (1 - p13) * pm_uk
        # para 50: >28 weeks of lost earning capacity. Those entering via the >=28-week
        # moderately-disabling descriptor satisfy it; 13-28 week entrants and mental-injury
        # entrants at 6-28 weeks generally do not.
        h = p13 * u['theta28'] + (1 - p13) * pm_uk * u['g28_mental']
        return t, h
    # No Annex E tariff entry exists for exposure, prophylaxis, decorporation, monitoring, or
    # minor injury. Note [2] excludes temporary mental anxiety. Only the disabling mental-injury
    # route is open, and it rarely carries >28 weeks of lost earning capacity.
    t = pm_uk * np.ones_like(p5)
    h = pm_uk * u['g28_mental']
    return t, h

def run():
    df = pd.read_csv(REP/'data/raw/incident_strata.csv')
    global rng
    rng = np.random.default_rng(SEED)
    g = draw_globals(NDRAW)
    n = NDRAW
    res = {}
    for inc, d in df.groupby('incident', sort=False):
        p5 = U(*P5_PRIOR.get(inc, (0,1)), n)
        acc = dict(N=0.0, kr=0.0, kr_s=0.0, kr_i=0.0, uk_t=0.0, uk_h=0.0, persons=0,
                   N_by={}, uk_t_by={}, uk_h_by={}, kr_by={})
        for _, row in d.iterrows():
            s, cnt = row.stratum, row.n; P = SCENARIO[s]
            M = U(*P['M'], n); f = U(*P['f'], n); phi = U(*P['phi'], n)
            c = U(*P['c'], n); Y = U(*P['Y'], n)
            if 'T_hi' in P: U(*P['T_hi'], n)          # keep the draw order identical to 01_model
            if s in CONSOL: U(*CONSOL[s], n)          # idem
            N = M + phi * f * g['H'] + c * g['H'] + Y
            u = dict(pm=g['pm'], theta13=uk['theta13'], theta28=uk['theta28'], lam=uk['lam'],
                     g28_disab_other=uk['g28_disab_other'], g28_mental=uk['g28_mental'])
            rk = reach_kr(s, p5, g['inclusive_pep'], g['pm'])
            rk_s = reach_kr(s, p5, np.zeros(n, bool), g['pm'])
            rk_i = reach_kr(s, p5, np.ones(n, bool), g['pm'])
            rt, rh = reach_uk(s, p5, u)
            acc['N'] += cnt * N; acc['persons'] += int(cnt)
            acc['kr'] += cnt * rk * N; acc['kr_s'] += cnt * rk_s * N; acc['kr_i'] += cnt * rk_i * N
            acc['uk_t'] += cnt * rt * N; acc['uk_h'] += cnt * rh * N
            acc['N_by'][s] = cnt * N; acc['uk_t_by'][s] = cnt * rt * N
            acc['uk_h_by'][s] = cnt * rh * N; acc['kr_by'][s] = cnt * rk_s * N
        res[inc] = (acc, d.label.iloc[0])
    return res, g

def q(x): return [float(np.percentile(x,5)), float(np.median(x)), float(np.percentile(x,95))]

if __name__ == '__main__':
    # UK parameters are drawn from a separate stream so the Korea draw sequence is untouched.
    r2 = np.random.default_rng(90210)
    uk = {k: r2.uniform(*v, NDRAW) for k, v in UK.items()}
    res, g = run()
    ref = json.load(open(REP/'facts/facts_model.json'))
    out = {'NDRAW': NDRAW, 'seed': SEED, 'uk_seed': 90210, 'UK_ranges': {k: list(v) for k,v in UK.items()}}
    print(f"{'incident':11s} {'KR ceiling':>22s} {'UK tariff':>22s} {'UK health-cost':>22s}  repro")
    for inc, (a, lab) in res.items():
        N = a['N']
        ck = a['kr']/N; cks = a['kr_s']/N; cki = a['kr_i']/N
        ct = a['uk_t']/N; ch = a['uk_h']/N
        ok = np.allclose(q(ck), ref[inc]['ceiling'], atol=2e-3)
        out[inc] = dict(label=lab, persons=a['persons'],
            crc_kr=q(ck), crc_kr_strict=q(cks), crc_kr_inclusive=q(cki),
            crc_uk_tariff=q(ct), crc_uk_health=q(ch),
            p_uk_tariff_below_kr_strict=float(np.mean(ct < cks)),
            p_uk_health_below_uk_tariff=float(np.mean(ch < ct)),
            uk_second_gate_loss=q(ct - ch),
            repro_korea=bool(ok), ref_ceiling=ref[inc]['ceiling'])
        f3 = lambda v: '[' + ', '.join(f'{x:.3f}' for x in v) + ']'
        print(f"{inc:11s} {f3(q(ck)):>22s} {f3(q(ct)):>22s} {f3(q(ch)):>22s}  {'OK' if ok else 'MISMATCH'}")
    json.dump(out, open(OUT/'facts_uk_ceiling.json','w'), indent=1)
    print('\nwrote', OUT/'facts_uk_ceiling.json')
