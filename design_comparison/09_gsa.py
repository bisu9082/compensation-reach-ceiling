"""Global sensitivity analysis (v5): partial rank correlation coefficients (PRCC) of the coverage ceiling and of the
D2 and D2a margins over a multiplier at equal outlay, on every uncertain input, per incident (strict reading where it
applies). PRCC: correlation of rank residuals after regressing out all other inputs' ranks."""
import json, importlib.util, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('m', ROOT / 'analysis/01_model.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.NDRAW = 4000
ALPHAS = np.concatenate([np.linspace(0, 2, 41), np.linspace(2.5, 50, 96)])
DF = pd.read_csv(ROOT / 'data/raw/incident_strata.csv')

def prcc(X, y):
    R = np.column_stack([rankdata(c) for c in X.T]); ry = rankdata(y); out = []
    for j in range(R.shape[1]):
        Z = np.column_stack([np.ones(len(ry)), np.delete(R, j, 1)])
        bx = np.linalg.lstsq(Z, R[:, j], rcond=None)[0]; by = np.linalg.lstsq(Z, ry, rcond=None)[0]
        ex = R[:, j] - Z @ bx; ey = ry - Z @ by
        out.append(float(np.corrcoef(ex, ey)[0, 1]))
    return out

res = {}
for inc, d in DF.groupby('incident', sort=False):
    m.rng = np.random.default_rng(20261116); g = m.draw_globals(m.NDRAW)
    m.COLLECT = {}
    tot, covA, payA, _ = m.simulate(d, g, ALPHAS)
    col = dict(m.COLLECT); m.COLLECT = None
    for k in ('tau', 'a', 'pm', 'H', 'delta', 'eps', 'iota'): col[k] = np.asarray(g[k], float)
    N = tot['N']; cr = covA / N; ceil = tot['N_reached'] / N
    out = {'ceiling': ceil}
    for k in ('D2', 'D2a'):
        G = tot[f'{k}_pay'] + tot[f'{k}_adm']; c = tot[f'{k}_cov'] / N
        ce = np.array([np.interp(G[i], payA[:, i], cr[:, i]) for i in range(m.NDRAW)]); out[f'{k}_margin'] = c - ce
    msk = ~g['inclusive_pep'] if inc in ('anthrax', 'goiania') else np.ones(m.NDRAW, bool)
    names = [k for k in col if np.ptp(col[k][msk]) > 0]
    X = np.column_stack([col[k][msk] for k in names])
    res[inc] = {}
    for oname, y in out.items():
        pc = prcc(X, y[msk])
        order = np.argsort(-np.abs(pc))
        res[inc][oname] = [dict(input=names[j], prcc=round(pc[j], 3)) for j in order[:6]]
json.dump(res, open(ROOT / 'facts/facts_gsa.json', 'w'), indent=1)
for inc, r in res.items():
    print(inc); [print('  ', o, [(x['input'], x['prcc']) for x in v[:4]]) for o, v in r.items()]
