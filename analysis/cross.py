
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import numpy as np, importlib.util as iu, pandas as pd, json
spec = iu.spec_from_file_location('t',_os.path.join(_D,'12_three_rulesets.py')); t = iu.module_from_spec(spec); spec.loader.exec_module(t)
m = t.m
df = pd.read_csv(m.REP/'data/raw/incident_strata.csv')
r2 = np.random.default_rng(90210)
m.uk = {k: r2.uniform(*v, m.NDRAW) for k,v in m.UK.items()}
m.rng = np.random.default_rng(m.SEED); n = m.NDRAW
g = m.draw_globals(n)
print(f"{'incident':11s} {'P(Korea>Japan)':>15s} {'P(UKtariff>Japan)':>19s} {'median KR-JP':>13s}")
res={}
for inc, d in df.groupby('incident', sort=False):
    p5 = m.U(*m.P5_PRIOR.get(inc,(0,1)), n)
    N=0.0; jp=0.0; kr=0.0; ukt=0.0
    for _, row in d.iterrows():
        s, cnt = row.stratum, row.n; P = m.SCENARIO[s]
        M=m.U(*P['M'],n); f=m.U(*P['f'],n); phi=m.U(*P['phi'],n); c=m.U(*P['c'],n); Y=m.U(*P['Y'],n)
        if 'T_hi' in P: m.U(*P['T_hi'],n)
        if s in m.CONSOL: m.U(*m.CONSOL[s],n)
        Nv = M + phi*f*g['H'] + c*g['H'] + Y
        u = dict(pm=g['pm'], **{k: m.uk[k] for k in ('theta13','theta28','lam','g28_disab_other','g28_mental')})
        N += cnt*Nv
        jp  += cnt*t.reach_jp(s, p5, np.zeros(n,bool))*Nv
        kr  += cnt*m.reach_kr(s, p5, np.zeros(n,bool), g['pm'])*Nv
        ukt += cnt*m.reach_uk(s, p5, u)[0]*Nv
    a,b,c_ = jp/N, kr/N, ukt/N
    pk=float(np.mean(b>a)); pu=float(np.mean(c_>a)); md=float(np.median(b-a))
    res[inc]=dict(p_kr_above_jp=pk, p_uktariff_above_jp=pu, median_kr_minus_jp=md)
    print(f"{inc:11s} {pk:15.3f} {pu:19.3f} {md:13.3f}")
json.dump(res, open(_os.path.join(_R,'facts','facts_crossing.json'),'w'), indent=1)
