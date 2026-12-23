
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
"""Regenerate the coverage-ceiling block of Table 5 for all four gates, strict legal reading."""
import numpy as np, pandas as pd, importlib.util as iu, json
spec = iu.spec_from_file_location('m',_os.path.join(_D,'11_uk_ceiling.py')); m = iu.module_from_spec(spec); spec.loader.exec_module(m)
spec3 = iu.spec_from_file_location('t',_os.path.join(_D,'12_three_rulesets.py')); t = iu.module_from_spec(spec3); spec3.loader.exec_module(t)
EXPOSED = {'exposed_pep','exposed_monitored','contam_internal','contam_external','contam_clothing'}
ORDER = ['tokyo','anthrax','goiania','polonium','salisbury','boston']

def run(pm_mode):
    df = pd.read_csv(m.REP/'data/raw/incident_strata.csv')
    r2 = np.random.default_rng(90210)
    m.uk = {k: r2.uniform(*v, m.NDRAW) for k,v in m.UK.items()}
    m.rng = np.random.default_rng(m.SEED)
    n = m.NDRAW
    g = m.draw_globals(n)
    base = g['pm'].copy()
    out = {}
    for inc, d in df.groupby('incident', sort=False):
        p5 = m.U(*m.P5_PRIOR.get(inc,(0,1)), n)
        A = dict(N=0.0, jp=0.0, kr=0.0, ukt=0.0, ukh=0.0)
        for _, row in d.iterrows():
            s, cnt = row.stratum, row.n; P = m.SCENARIO[s]
            M=m.U(*P['M'],n); f=m.U(*P['f'],n); phi=m.U(*P['phi'],n); c=m.U(*P['c'],n); Y=m.U(*P['Y'],n)
            if 'T_hi' in P: m.U(*P['T_hi'],n)
            if s in m.CONSOL: m.U(*m.CONSOL[s],n)
            N = M + phi*f*g['H'] + c*g['H'] + Y
            kind, val = pm_mode
            if kind=='base':      pm = base
            elif kind=='fixed':   pm = np.full(n, val)
            elif kind=='unif':    pm = m.rng.uniform(0, val, n) if False else np.random.default_rng(11).uniform(0,val,n)
            elif kind=='expo':    pm = np.full(n, val) if s in EXPOSED else base
            g['pm'] = pm
            u = dict(pm=pm, theta13=m.uk['theta13'], theta28=m.uk['theta28'], lam=m.uk['lam'],
                     g28_disab_other=m.uk['g28_disab_other'], g28_mental=m.uk['g28_mental'])
            strict = np.zeros(n, bool)
            rj = t.reach_jp(s, p5, strict)
            rk = m.reach_kr(s, p5, strict, pm)
            rt, rh = m.reach_uk(s, p5, u)
            A['N'] += cnt*N; A['jp'] += cnt*rj*N; A['kr'] += cnt*rk*N
            A['ukt'] += cnt*rt*N; A['ukh'] += cnt*rh*N
        Nt = A['N']
        out[inc] = {k: float(np.median(A[k]/Nt))*100 for k in ('jp','kr','ukt','ukh')}
    g['pm'] = base
    return out

VARS = [('Main analysis',('base',None)),
        ('Mental-health pass share fixed at 0\\%',('fixed',0.0)),
        ('Mental-health pass share fixed at 20\\%',('fixed',0.2)),
        ('Mental-health pass share fixed at 40\\%',('fixed',0.4)),
        ('Mental-health pass share fixed at 80\\%',('fixed',0.8)),
        ('Mental-health pass share $\\sim U(0,0.5)$',('unif',0.5)),
        ('Mental-health pass share 40\\% for exposed strata only',('expo',0.4)),
        ('Mental-health pass share 70\\% for exposed strata only',('expo',0.7))]
res={}
for lab,mode in VARS: res[lab]=run(mode)
json.dump(res, open(_os.path.join(_R,'facts','facts_tab5_allgates.json'),'w'), indent=1)
for lab,_ in VARS:
    r=res[lab]
    for gate,gn in [('jp','Japan'),('kr','Korea'),('ukt','UK tariff'),('ukh','UK health')]:
        print(f"{lab[:46]:46s} {gn:10s} "+" ".join(f"{r[i][gate]:5.0f}" for i in ORDER))
    print()
