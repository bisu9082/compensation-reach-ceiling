"""CRC as a function of the exposure ratio rho, holding everything else at the stated ranges.

Synthetic two-stratum event: one person passing the qualifying condition (longer-treatment
stratum) and rho persons with documented medical contact who do not (monitoring only).
"""
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import json, numpy as np, importlib.util as iu
spec = iu.spec_from_file_location('s',_os.path.join(_D,'13_sobol.py')); S = iu.module_from_spec(spec); spec.loader.exec_module(S)

N = 40000
rg = np.random.default_rng(31415)
def draw(lo, hi): return rg.uniform(lo, hi, N)

def crc_at(rho):
    strata = ['injury_long', 'exposed_monitored']; counts = [1.0, float(rho)]
    sp = S.build_spec('generic', strata)
    names = [x[0] for x in sp]
    lo = np.array([x[1] for x in sp]); hi = np.array([x[2] for x in sp])
    X = lo + (hi-lo)*rg.random((N, len(names)))
    out = S.model(X, names, strata, counts)
    return {k: (float(np.percentile(v,5)), float(np.median(v)), float(np.percentile(v,95)))
            for k, v in out.items() if k.startswith('crc')}

RHO = np.concatenate([np.array([0.0]), np.logspace(np.log10(0.3), np.log10(3000), 36)])
res = {k: {'lo':[], 'md':[], 'hi':[]} for k in ('crc_jp','crc_kr','crc_ukt','crc_ukh')}
for r in RHO:
    c = crc_at(r)
    for k in res:
        res[k]['lo'].append(c[k][0]); res[k]['md'].append(c[k][1]); res[k]['hi'].append(c[k][2])

OBS = {'tokyo':4699/1364, 'anthrax':10000/22, 'goiania':229/20,
       'polonium':753/1, 'salisbury':46/5, 'boston':143/89}
json.dump(dict(rho=RHO.tolist(), curves=res, observed=OBS), open(_os.path.join(_R,'facts','facts_crc_rho.json'),'w'), indent=1)
print(f"{'rho':>8s} " + ' '.join(f'{k[4:]:>8s}' for k in res))
for i, r in enumerate(RHO):
    if i % 5 == 0 or i == len(RHO)-1:
        print(f'{r:8.1f} ' + ' '.join(f"{res[k]['md'][i]:8.3f}" for k in res))
print('\nobserved exposure ratio per incident (Korea gate):')
for k, v in sorted(OBS.items(), key=lambda t: t[1]): print(f'  {k:11s} {v:8.2f}')
