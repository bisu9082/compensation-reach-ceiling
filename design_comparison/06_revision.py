"""Revision analyses requested in round-2 review (all scenario-based; common random numbers per variant).
1 gate-coding shake (mental-health pass share p_m fixed)      -> facts_revision.json['pm_shake']
2 alternative victim units (denominator rules)                 -> ['units']
3 within-incident exposure sweep (comparative static for P2)   -> ['exposure_sweep']
4 take-up break-even for D2/D3/D4 vs D1 at equal outlay        -> ['takeup']
5 other public payers fund prophylaxis/monitoring              -> ['public_payer']
6 consolation not counted against health-cost need             -> ['consol_nonfungible']
7 statutory average wage W +-30% (caps in W)                   -> ['wage']
"""
import json, importlib.util, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('m', ROOT / 'analysis/01_model.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.NDRAW = 4000
ALPHAS = np.concatenate([np.linspace(0, 2, 41), np.linspace(2.5, 50, 96)])
DF = pd.read_csv(ROOT / 'data/raw/incident_strata.csv')
SEED = 20261116
DEFAULTS = dict(PI_FIXED=None, DIST='uniform', PUBLIC_EXPOSED=False, CONSOL_COUNTED=True, CONSOL_FUNGIBLE=True, PM_FIXED=None, TAU_FIXED=None, MULT_DEATH=False, RHO_EXPOSED=1.0, KAPPA=1.0, PM_EXPOSED=None, ERRORS=True, EMPLOY=False, OUTREACH=False)

def q(x): x = np.asarray(x); return [float(np.percentile(x, 5)), float(np.median(x)), float(np.percentile(x, 95))]

def run_one(d, p5_prior=None, **sw):
    for k, v in {**DEFAULTS, **sw}.items(): setattr(m, k, v)
    m.rng = np.random.default_rng(SEED)
    g = m.draw_globals(m.NDRAW)
    tot, covA, payA, _ = m.simulate(d, g, ALPHAS, p5_prior=p5_prior)
    N = tot['N']; ceil = tot['N_reached'] / N; cov0 = tot['cov0'] / N; cr = covA / N
    out = dict(ceiling=q(ceil), cov0=q(cov0))
    for lab, key in (('D2a', 'D2a'), ('D2b', 'D2b'), ('D2', 'D2'), ('D3', 'D3'), ('D4', 'D4')):
        G = tot[f'{key}_pay'] + tot[f'{key}_adm']; c = tot[f'{key}_cov'] / N
        ce = np.array([np.interp(G[i], payA[:, i], cr[:, i]) for i in range(m.NDRAW)])
        out[f'{lab}_cov'] = q(c); out[f'share_{lab}_beats_D1'] = float(np.mean(c > ce))
        if 'inclusive' in sw.get('_split', ''):
            pass
        out[f'_{lab}_win'] = (c > ce)
    ccr = tot['covC'] / N
    for lab in ('D2', 'D2b'):
        G = tot[f'{lab}_pay'] + tot[f'{lab}_adm']; c = tot[f'{lab}_cov'] / N
        cc = np.array([np.interp(G[i], tot['payC'][:, i], ccr[:, i]) for i in range(m.NDRAW)])
        out[f'_{lab}_winCE'] = (c > cc); out[f'share_{lab}_beats_CE'] = float(np.mean(c > cc))
        cd = np.array([np.interp(G[i], payA[:, i], cr[:, i]) for i in range(m.NDRAW)])
        out[f'_{lab}_winBest'] = (c > np.maximum(cc, cd))
    out['_cov0'] = cov0
    out['_incl'] = g['inclusive_pep']; out['_ceil'] = ceil
    return out

def clean(o): return {k: v for k, v in o.items() if not k.startswith('_')}

def strata(inc): return DF[DF.incident == inc].copy()

res = {}
# 1 p_m shake
res['pm_shake'] = {}
for pm in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8):
    for inc in DF.incident.unique():
        o = run_one(strata(inc), PM_FIXED=pm)
        r = clean(o)
        if inc in ('anthrax', 'goiania'):
            r['ceiling_strict'] = q(o['_ceil'][~o['_incl']]); r['ceiling_inclusive'] = q(o['_ceil'][o['_incl']])
            r['share_D3_beats_D1_strict'] = float(np.mean(o['_D3_win'][~o['_incl']]))
        res['pm_shake'].setdefault(str(pm), {})[inc] = r

# 2 alternative victim units
def replace(inc, changes, label):
    d = strata(inc)
    for st, n in changes.items():
        if st in d.stratum.values:
            if n == 0: d = d[d.stratum != st]
            else: d.loc[d.stratum == st, 'n'] = n
        elif n > 0:
            row = d.iloc[0].copy(); row['stratum'] = st; row['n'] = n; d = pd.concat([d, row.to_frame().T])
    d['n'] = d['n'].astype(float); d['label'] = label
    return d
UNITS = {
    'polonium_above_reporting_139': ('polonium', {'exposed_monitored': 139}),
    'polonium_ge6mSv_17': ('polonium', {'exposed_monitored': 17}),
    'salisbury_potential_contact_131': ('salisbury', {'exposed_monitored': 128}),   # 131 contacts include the 3 admitted (counted in injury_long)
    'anthrax_took_one_dose_5343': ('anthrax', {'exposed_pep': 5343}),
    'goiania_with_screened': ('goiania', {'exposed_monitored': 112551}),
}
res['units'] = {}
for lab, (inc, ch) in UNITS.items():
    d = replace(inc, ch, lab); o = run_one(d)
    r = clean(o); r['persons'] = float(d.n.sum())
    r['exposed_uninjured_share'] = float(d[d.stratum.isin(('exposed_pep', 'exposed_monitored', 'contam_external', 'contam_clothing'))].n.sum() / d.n.sum())
    if inc in ('anthrax', 'goiania'):
        r['ceiling_strict'] = q(o['_ceil'][~o['_incl']]); r['ceiling_inclusive'] = q(o['_ceil'][o['_incl']]); r['share_D3_beats_D1_strict'] = float(np.mean(o['_D3_win'][~o['_incl']]))
    res['units'][lab] = r
for lab, prior in (('tokyo_p5_uniform01', (0.0, 1.0)), ('boston_p5_hospital_nights_only', (10/69, 51/69))):
    inc = lab.split('_')[0]; o = run_one(strata(inc), p5_prior=prior); res['units'][lab] = clean(o)

# 3 exposure sweep: add an exposed-uninjured stratum to an injury-only incident, holding everything else fixed
res['exposure_sweep'] = {}
for inc in ('tokyo', 'boston'):
    base = strata(inc); n_inj = base.n.sum()
    for ratio in (0, 0.25, 0.5, 1, 2, 4, 8, 16):
        d = replace(inc, {'exposed_monitored': ratio * n_inj}, f'{inc}_x{ratio}') if ratio > 0 else base
        o = run_one(d)
        res['exposure_sweep'].setdefault(inc, {})[str(ratio)] = dict(exposed_share=ratio / (1 + ratio), ceiling=q(o['_ceil']),
                                                                   share_D3_beats_D1=o['share_D3_beats_D1'])

# 4 take-up break-even (claims and registry take-up fixed at the same value t)
res['takeup'] = {}
grid = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9]
for inc in DF.incident.unique():
    rows = {}
    for t in grid:
        o = run_one(strata(inc), TAU_FIXED=t)
        r = {f'share_{k}_beats_D1': o[f'share_{k}_beats_D1'] for k in ('D2a', 'D2', 'D3', 'D4')}
        if inc in ('anthrax', 'goiania'):
            for k in ('D2a', 'D2', 'D3', 'D4'):
                r[f'share_{k}_beats_D1_strict'] = float(np.mean(o[f'_{k}_win'][~o['_incl']]))
                r[f'share_{k}_beats_D1_inclusive'] = float(np.mean(o[f'_{k}_win'][o['_incl']]))
        rows[str(t)] = r
    def tstar(key):
        xs = np.array(grid); ys = np.array([rows[str(t)][key] for t in grid])
        if ys[0] >= 0.5: return float(grid[0])   # at or below lowest grid value
        if ys[-1] < 0.5: return None
        i = int(np.argmax(ys >= 0.5)); return float(np.interp(0.5, [ys[i - 1], ys[i]], [xs[i - 1], xs[i]]))
    keys = ['share_D2a_beats_D1', 'share_D2_beats_D1', 'share_D3_beats_D1', 'share_D4_beats_D1']
    if inc in ('anthrax', 'goiania'): keys += [k + s for k in keys for s in ('_strict', '_inclusive')]
    res['takeup'][inc] = dict(grid=rows, tstar={k.replace('share_', '').replace('_beats_D1', ''): tstar(k) for k in keys})

# 5-7 other sensitivities
for name, sw in (('public_payer', dict(PUBLIC_EXPOSED=True)), ('consol_nonfungible', dict(CONSOL_FUNGIBLE=False)), ('mult_scales_death', dict(MULT_DEATH=True)), ('no_errors', dict(ERRORS=False)), ('employment', dict(EMPLOY=True))):
    res[name] = {}
    for inc in DF.incident.unique():
        o = run_one(strata(inc), **sw); r = clean(o); r['cov0'] = q(o['_cov0'])
        if inc in ('anthrax', 'goiania'):
            for k in ('D2a', 'D2b', 'D2', 'D3', 'D4'): r[f'share_{k}_beats_D1_strict'] = float(np.mean(o[f'_{k}_win'][~o['_incl']]))
        if inc in ('anthrax', 'goiania'): r['ceiling_strict'] = q(o['_ceil'][~o['_incl']]); r['ceiling_inclusive'] = q(o['_ceil'][o['_incl']])
        res[name][inc] = r
res['wage'] = {}
W0 = m.W_KRW
for f in (0.7, 1.3):
    m.CAP_Y = 15_000_000 / (W0 * f); m.CAP_T = 50_000_000 / (W0 * f)
    res['wage'][str(f)] = {}
    for inc in DF.incident.unique():
        o = run_one(strata(inc)); rr = clean(o)
        if inc in ('anthrax', 'goiania'): rr['share_D2_beats_D1_strict'] = float(np.mean(o['_D2_win'][~o['_incl']]))
        res['wage'][str(f)][inc] = rr
m.CAP_Y = 15_000_000 / W0; m.CAP_T = 50_000_000 / W0
# p_m threshold: smallest p_m on the grid at which an exposure-dominated median ceiling reaches Boston's at the same p_m
grid_pm = sorted(res['pm_shake'], key=float)
def cm(o, i): return o['ceiling_strict'][1] if i in ('anthrax', 'goiania') else o['ceiling'][1]
res['pm_threshold'] = {}
for i in ('polonium', 'salisbury', 'anthrax', 'goiania'):
    xs = [float(p) for p in grid_pm]; gap = [cm(res['pm_shake'][p][i], i) - res['pm_shake'][p]['boston']['ceiling'][1] for p in grid_pm]
    res['pm_threshold'][i] = dict(gap_by_pm=dict(zip(grid_pm, gap)), pm_star=(None if max(gap) < 0 else float(np.interp(0, gap, xs))))
# wide mental-health prior U(0, 0.5), paired draws across incidents
m.PM = (0.0, 0.5); wide = {}
for i in DF.incident.unique(): wide[i] = run_one(strata(i))
m.PM = (0.0, 0.2)
res['pm_wide'] = {i: dict(ceiling=wide[i]['ceiling'], **({'ceiling_strict': q(wide[i]['_ceil'][~wide[i]['_incl']])} if i in ('anthrax', 'goiania') else {})) for i in wide}
res['pm_wide']['share_below_boston'] = {i: float(np.mean((wide[i]['_ceil'] < wide['boston']['_ceil'])[~wide[i]['_incl']] if i in ('anthrax', 'goiania') else (wide[i]['_ceil'] < wide['boston']['_ceil']))) for i in ('polonium', 'salisbury', 'anthrax', 'goiania', 'tokyo')}
# exposed-only mental-health pass share (P2 falsifier as stated in Section 2.2): raise p_m only for exposed strata
res['pm_exposed'] = {}
for pe in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    res['pm_exposed'][str(pe)] = {}
    for inc in DF.incident.unique():
        o = run_one(strata(inc), PM_EXPOSED=pe)
        res['pm_exposed'][str(pe)][inc] = dict(ceiling=o['ceiling'], **({'ceiling_strict': q(o['_ceil'][~o['_incl']])} if inc in ('anthrax', 'goiania') else {}))
gpe = sorted(res['pm_exposed'], key=float); res['pm_exposed_threshold'] = {}
bost = res['pm_shake']['0.1']['boston']['ceiling'][1]   # Boston at its main-analysis pass share (median of U(0,0.2))
for i in ('polonium', 'salisbury', 'anthrax', 'goiania'):
    gap = [cm(res['pm_exposed'][p][i], i) - bost for p in gpe]
    res['pm_exposed_threshold'][i] = dict(gap_by_pm=dict(zip(gpe, gap)), pm_star=(None if max(gap) < 0 else float(np.interp(0, gap, [float(p) for p in gpe]))))
# take-up grid with consolation not counted against need
res['takeup_consol_nonfungible'] = {}
for inc in DF.incident.unique():
    rows = {}
    for t in grid:
        o = run_one(strata(inc), TAU_FIXED=t, CONSOL_FUNGIBLE=False)
        rows[str(t)] = {f'share_{k}_beats_D1' + ('_strict' if inc in ('anthrax', 'goiania') else ''): float(np.mean(o[f'_{k}_win'][~o['_incl']] if inc in ('anthrax', 'goiania') else o[f'_{k}_win'])) for k in ('D2a', 'D2')}
    res['takeup_consol_nonfungible'][inc] = rows
res['tstar_consol_nonfungible'] = {}
for inc, rows in res['takeup_consol_nonfungible'].items():
    res['tstar_consol_nonfungible'][inc] = {}
    for k in ('D2a', 'D2'):
        key = [kk for kk in rows[str(grid[0])] if kk.startswith(f'share_{k}_')][0]
        ys = np.array([rows[str(t)][key] for t in grid]); xs = np.array(grid)
        if ys[0] >= 0.5: v = float(grid[0])
        elif ys[-1] < 0.5: v = None
        else:
            i = int(np.argmax(ys >= 0.5)); v = float(np.interp(0.5, [ys[i - 1], ys[i]], [xs[i - 1], xs[i]]))
        res['tstar_consol_nonfungible'][inc][k] = v
# distribution shape: symmetric triangular instead of uniform for every range
res['triangular'] = {}; res['committee_exception'] = {}
for inc in DF.incident.unique():
    o = run_one(strata(inc), DIST='triangular'); r = clean(o)
    if inc in ('anthrax', 'goiania'):
        for k in ('D2a', 'D2'): r[f'share_{k}_beats_D1_strict'] = float(np.mean(o[f'_{k}_win'][~o['_incl']]))
        r['share_D2_beats_CE_strict'] = float(np.mean(o['_D2_winCE'][~o['_incl']])); r['ceiling_strict'] = q(o['_ceil'][~o['_incl']])
    res['triangular'][inc] = r
# committee-exception approval probabilities fixed (pi_inj, pi_exp)
res['ce_approval'] = {}
for pis in ((0.6, 0.3), (1.0, 0.6), (1.0, 1.0)):
    key = f'inj{pis[0]}_exp{pis[1]}'; res['ce_approval'][key] = {}
    for inc in DF.incident.unique():
        o = run_one(strata(inc), PI_FIXED=pis)
        msk = ~o['_incl'] if inc in ('anthrax', 'goiania') else np.ones_like(o['_incl'], bool)
        res['ce_approval'][key][inc] = dict(D2_beats_CE=float(np.mean(o['_D2_winCE'][msk])), D2_beats_best=float(np.mean(o['_D2_winBest'][msk])))
# consolation paid but not counted against health-cost need (accounting variant)
res['consol_not_counted'] = {}; res['tstar_consol_not_counted'] = {}
for inc in DF.incident.unique():
    o = run_one(strata(inc), CONSOL_COUNTED=False); r = clean(o)
    if inc in ('anthrax', 'goiania'):
        for k in ('D2a', 'D2'): r[f'share_{k}_beats_D1_strict'] = float(np.mean(o[f'_{k}_win'][~o['_incl']]))
        r['cov0_strict'] = q(o['_cov0'][~o['_incl']]); r['ceiling_strict'] = q(o['_ceil'][~o['_incl']])
    res['consol_not_counted'][inc] = r
    res['tstar_consol_not_counted'][inc] = {}
    rows = {}
    for t in grid:
        o = run_one(strata(inc), TAU_FIXED=t, CONSOL_COUNTED=False)
        rows[t] = {k: float(np.mean(o[f'_{k}_win'][~o['_incl']] if inc in ('anthrax', 'goiania') else o[f'_{k}_win'])) for k in ('D2a', 'D2')}
    for k in ('D2a', 'D2'):
        ys = np.array([rows[t][k] for t in grid]); xs = np.array(grid)
        if ys[0] >= 0.5: v = float(grid[0])
        elif ys[-1] < 0.5: v = None
        else:
            i = int(np.argmax(ys >= 0.5)); v = float(np.interp(0.5, [ys[i - 1], ys[i]], [xs[i - 1], xs[i]]))
        res['tstar_consol_not_counted'][inc][k] = v
# high inclusion error: claims from outside the documented list up to as large as documented excluded claims
m.DESIGN = dict(m.DESIGN); m.DESIGN['iota'] = (0.5, 1.0)
res['high_inclusion'] = {}
for inc in DF.incident.unique():
    o = run_one(strata(inc)); r = clean(o)
    if inc in ('anthrax', 'goiania'):
        for k in ('D2a', 'D2', 'D3', 'D4'): r[f'share_{k}_beats_D1_strict'] = float(np.mean(o[f'_{k}_win'][~o['_incl']]))
    res['high_inclusion'][inc] = r
m.DESIGN['iota'] = (0.0, 0.3)
# bootstrap intervals for common-take-up break-evens (resampling draws, paired across grid points)
def boot_tstar(wins, B=400, seed=11):
    rr = np.random.default_rng(seed); n = wins.shape[1]; xs = np.array(grid); out = []
    for _ in range(B):
        idx = rr.integers(0, n, n); ys = wins[:, idx].mean(1)
        if ys[0] >= 0.5: out.append(grid[0]); continue
        if ys[-1] < 0.5: out.append(np.nan); continue
        i = int(np.argmax(ys >= 0.5)); out.append(float(np.interp(0.5, [ys[i - 1], ys[i]], [xs[i - 1], xs[i]])))
    out = np.array(out); fin = out[np.isfinite(out)]
    return dict(p05=float(np.percentile(fin, 5)) if fin.size else None, p95=float(np.percentile(fin, 95)) if fin.size else None, share_not_reached=float(np.mean(~np.isfinite(out))))
res['tstar_boot'] = {}
for spec, sw in (('main', {}), ('without_consolation', dict(CONSOL_FUNGIBLE=False))):
    res['tstar_boot'][spec] = {}
    for inc in DF.incident.unique():
        W = {k: [] for k in ('D2a', 'D2')}
        for t in grid:
            o = run_one(strata(inc), TAU_FIXED=t, **sw)
            msk = ~o['_incl'] if inc in ('anthrax', 'goiania') else np.ones_like(o['_incl'], bool)
            for k in W: W[k].append(o[f'_{k}_win'][msk])
        res['tstar_boot'][spec][inc] = {k: boot_tstar(np.array(v, float)) for k, v in W.items()}
res['config'] = dict(NDRAW=m.NDRAW, seed=SEED, takeup_grid=grid)
json.dump(res, open(ROOT / 'facts/facts_revision.json', 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('units', 'exposure_sweep')}, indent=0)[:3000])
print({inc: v['tstar'] for inc, v in res['takeup'].items()})
print({pm: {inc: round(v['ceiling'][1], 3) for inc, v in r.items()} for pm, r in res['pm_shake'].items()})
print('public', {inc: (round(v['ceiling'][1], 3), v['share_D3_beats_D1'], v['share_D2_beats_D1']) for inc, v in res['public_payer'].items()})
print('wage', {f: {inc: v['share_D3_beats_D1'] for inc, v in r.items()} for f, r in res['wage'].items()})
