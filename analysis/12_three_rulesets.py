"""W2: Japan's 2008 Aum relief rules as a third rule set, with an observed validation target.

Japan, Act on Payment of Benefits to Victims of Aum Shinrikyo Crimes (Act 80 of 2008):
  art. 2(3): "shobyo" (injury or illness) means BODILY harm whose outpatient treatment period
             was one day or more. Mental injury is not bodily harm, so there is no mental-health
             route, unlike Korea's five-week treatment gate.
  art. 5(1)(iii)(a): "serious injury or illness" = outpatient treatment period of one month or
             more. JPY 1,000,000. (b) otherwise JPY 100,000.
  art. 5(1)(i): death, JPY 20,000,000 to the bereaved.
  art. 5(1)(ii): disability by grade. Requiring care (grades 1-2 with constant or occasional
             care) JPY 30,000,000; severe (grades 1-3 otherwise) JPY 20,000,000;
             other (grades 4-14) JPY 5,000,000.
  art. 6(2): applications only within two years of commencement (18 Dec 2008); receipt closed
             17 Dec 2010.

Gate architecture of the three rule sets:
  Japan : duration threshold 1 day, bodily harm only, no mental route
  Korea : duration threshold 5 weeks (35 days), mental-health treatment counts
  UK    : duration threshold 13 weeks (seriously disabling) or 28 weeks (moderately disabling)
          for the illness route; disabling mental injury 6 weeks with specialist confirmation;
          and for special expenses a second test of more than 28 weeks of lost earning capacity
"""
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import json, numpy as np, pandas as pd, importlib.util as iu
spec = iu.spec_from_file_location('m',_os.path.join(_D,'11_uk_ceiling.py')); m = iu.module_from_spec(spec); spec.loader.exec_module(m)

def reach_jp(stratum, p5, inclusive):
    """Japan: any bodily injury or illness with >=1 day of outpatient treatment qualifies.
    Monitoring or bioassay alone is not 'shobyo' (no bodily harm), so it never qualifies.
    Prophylaxis and decorporation sit on the same strict/inclusive switch as in the Korea run."""
    one = np.ones_like(p5)
    if stratum in ('death','disab_care','disab_other','injury_long','injury_short'): return one
    if stratum in ('exposed_pep','contam_internal'): return np.where(inclusive, 1.0, 0.0)
    return np.zeros_like(p5)

def main():
    df = pd.read_csv(m.REP/'data/raw/incident_strata.csv')
    r2 = np.random.default_rng(90210)
    m.uk = {k: r2.uniform(*v, m.NDRAW) for k,v in m.UK.items()}
    m.rng = np.random.default_rng(m.SEED)
    n = m.NDRAW
    g = m.draw_globals(n)
    out = {}
    for inc, d in df.groupby('incident', sort=False):
        p5 = m.U(*m.P5_PRIOR.get(inc,(0,1)), n)
        A = dict(N=0.0, jp=0.0, jp_s=0.0, kr=0.0, kr_s=0.0, ukt=0.0, ukh=0.0)
        by = {}
        for _, row in d.iterrows():
            s, cnt = row.stratum, row.n; P = m.SCENARIO[s]
            M=m.U(*P['M'],n); f=m.U(*P['f'],n); phi=m.U(*P['phi'],n); c=m.U(*P['c'],n); Y=m.U(*P['Y'],n)
            if 'T_hi' in P: m.U(*P['T_hi'],n)
            if s in m.CONSOL: m.U(*m.CONSOL[s],n)
            N = M + phi*f*g['H'] + c*g['H'] + Y
            u = dict(pm=g['pm'], **{k: m.uk[k] for k in ('theta13','theta28','lam','g28_disab_other','g28_mental')})
            rj  = reach_jp(s, p5, g['inclusive_pep'])
            rjs = reach_jp(s, p5, np.zeros(n, bool))
            rk  = m.reach_kr(s, p5, g['inclusive_pep'], g['pm'])
            rks = m.reach_kr(s, p5, np.zeros(n, bool), g['pm'])
            rt, rh = m.reach_uk(s, p5, u)
            A['N'] += cnt*N; A['jp'] += cnt*rj*N; A['jp_s'] += cnt*rjs*N
            A['kr'] += cnt*rk*N; A['kr_s'] += cnt*rks*N
            A['ukt'] += cnt*rt*N; A['ukh'] += cnt*rh*N
            by[s] = dict(N=cnt*N, jp=cnt*rjs*N, kr=cnt*rks*N, ukt=cnt*rt*N, ukh=cnt*rh*N)
        N = A['N']
        out[inc] = dict(label=d.label.iloc[0],
            crc_jp=m.q(A['jp']/N), crc_jp_strict=m.q(A['jp_s']/N),
            crc_kr=m.q(A['kr']/N), crc_kr_strict=m.q(A['kr_s']/N),
            crc_uk_tariff=m.q(A['ukt']/N), crc_uk_health=m.q(A['ukh']/N),
            by_stratum={s: {k: float(np.median(v/N)) for k,v in dd.items()} for s,dd in by.items()})
    return out

if __name__ == '__main__':
    out = main()
    json.dump(out, open(_os.path.join(_R,'facts','facts_three_rulesets.json'),'w'), indent=1)
    hdr = ['Japan(1d)','Korea(5wk)','UK tariff','UK health']
    print(f"{'incident':11s} " + " ".join(f'{h:>20s}' for h in hdr))
    f3 = lambda v: '['+', '.join(f'{x:.3f}' for x in v)+']'
    for inc, r in out.items():
        print(f"{inc:11s} " + " ".join(f'{f3(r[k]):>20s}' for k in
              ('crc_jp_strict','crc_kr_strict','crc_uk_tariff','crc_uk_health')))
    print('\nStrict reading throughout (prophylaxis/decorporation NOT counted as treatment).')
