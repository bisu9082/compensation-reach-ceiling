"""W1b: UK ceiling on the residual need basis after universal provision.

CICS 2012 para 51(b): a special expenses payment is made only for expenses "for which provision,
or similar provision, is not available free of charge from another source". NHS treatment is free
at the point of use, so acute treatment (M) and clinical follow-up (f) are not recoverable because
they are already provided, not because the gate excludes them. Adult social care in England is
means-tested, so care (c) remains out-of-pocket need; lost earnings (Y) are not NHS-provided.

Residual need basis for the UK: N_res = c*H + Y.
Reported separately from the comparable full-need basis; the denominators differ.
"""
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import numpy as np, importlib.util as iu, json
spec = iu.spec_from_file_location('m',_os.path.join(_D,'11_uk_ceiling.py')); m = iu.module_from_spec(spec); spec.loader.exec_module(m)
r2 = np.random.default_rng(90210)
m.uk = {k: r2.uniform(*v, m.NDRAW) for k,v in m.UK.items()}
rng_seed = m.SEED; n = m.NDRAW
m.rng = np.random.default_rng(rng_seed)
g = m.draw_globals(n)
df = __import__('pandas').read_csv(m.REP/'data/raw/incident_strata.csv')
out = {}
print(f"{'incident':11s} {'NHS-covered share':>18s} {'CRC UK health (full)':>21s} {'CRC UK health (residual)':>25s}")
for inc, d in df.groupby('incident', sort=False):
    p5 = m.U(*m.P5_PRIOR.get(inc,(0,1)), n)
    N=0.0; Nres=0.0; h_full=0.0; h_res=0.0; t_res=0.0
    for _, row in d.iterrows():
        s, cnt = row.stratum, row.n; P = m.SCENARIO[s]
        M=m.U(*P['M'],n); f=m.U(*P['f'],n); phi=m.U(*P['phi'],n); c=m.U(*P['c'],n); Y=m.U(*P['Y'],n)
        if 'T_hi' in P: m.U(*P['T_hi'],n)
        if s in m.CONSOL: m.U(*m.CONSOL[s],n)
        Nf = M + phi*f*g['H'] + c*g['H'] + Y
        Nr = c*g['H'] + Y
        u = dict(pm=g['pm'], **{k: m.uk[k] for k in ('theta13','theta28','lam','g28_disab_other','g28_mental')})
        rt, rh = m.reach_uk(s, p5, u)
        N += cnt*Nf; Nres += cnt*Nr
        h_full += cnt*rh*Nf; h_res += cnt*rh*Nr; t_res += cnt*rt*Nr
    nhs = np.median(1 - Nres/N)
    out[inc] = dict(nhs_covered_share=m.q(1-Nres/N), crc_uk_health_full=m.q(h_full/N),
                    crc_uk_health_residual=m.q(h_res/np.maximum(Nres,1e-12)),
                    crc_uk_tariff_residual=m.q(t_res/np.maximum(Nres,1e-12)))
    f3=lambda v:'['+', '.join(f'{x:.3f}' for x in v)+']'
    print(f"{inc:11s} {f3(m.q(1-Nres/N)):>18s} {f3(m.q(h_full/N)):>21s} {f3(m.q(h_res/np.maximum(Nres,1e-12))):>25s}")
json.dump(out, open(_os.path.join(_R,'facts','facts_uk_nhs.json'),'w'), indent=1)
print('\nwrote facts_uk_nhs.json')
