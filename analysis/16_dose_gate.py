"""S2: does a dose-conditioned gate dissolve the legal-reading uncertainty?

The headline from W3 is that a single question of statutory interpretation, whether prophylaxis or
decorporation counts as treatment, accounts for 96 to 99 per cent of the ceiling's variance for the
anthrax letters and for Goiania. That claim holds only if the gate cannot distinguish within those
groups. Where measured dose exists, it can.

Measured dose available:
  London Po-210  753 urine-monitored; 139 above the reporting level; 53 above 1 mSv; 17 at or above
                 6 mSv (Bailey et al., HPA-RPD-067). Bands: >=6 mSv 17; 1 to 6 mSv 36;
                 reporting to 1 mSv 86; below reporting 614.
  Goiania        50 with internal contamination, of whom 30 were in semi-isolation hostels and are
                 coded contam_internal; 79 external; 120 clothing or shoes only (Goias SES).
  US anthrax     about 10,000 offered 60-day prophylaxis on the basis of building and mail-handling
                 exposure. NO dose measurement exists. A dose-conditioned gate is not computable.

Need per person is held at the exposed-monitored ranges for every dose band. No dose-stratified
cost data exist, so the test isolates the gate and does not vary need with dose.
"""
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import json, numpy as np, importlib.util as iu
spec = iu.spec_from_file_location('S',_os.path.join(_D,'13_sobol.py')); S = iu.module_from_spec(spec); spec.loader.exec_module(S)

# dose bands inherit the exposed-monitored need ranges
for b in ('dose_ge6','dose_1to6','dose_rep1','dose_below'):
    S.SCEN[b] = S.SCEN['exposed_monitored']
S.EXPOSED = S.EXPOSED + ('dose_ge6','dose_1to6','dose_rep1','dose_below')

PO = [('death',1.0), ('dose_ge6',17.0), ('dose_1to6',36.0), ('dose_rep1',86.0), ('dose_below',614.0)]
GO = [('death',4.0), ('disab_other',1.0), ('injury_long',15.0),
      ('contam_internal',30.0), ('contam_external',79.0), ('contam_clothing',120.0)]
QUAL_BY_GATE = {
    'treatment':  set(),                                   # current: every band gets the mental route only
    'reporting':  {'dose_ge6','dose_1to6','dose_rep1'},    # 139 qualify
    '1mSv':       {'dose_ge6','dose_1to6'},                # 53 qualify
    '6mSv':       {'dose_ge6'},                            # 17 qualify
    'internal':   {'contam_internal'},                     # Goiania: confirmed internal uptake
}

def model(X, names, strata, counts, qual):
    g = {n: X[:, i] for i, n in enumerate(names)}
    n = X.shape[0]
    H = S.H_SET[np.minimum((g['H_u']*4).astype(int), 3)]
    p5 = g['p5']; pm = g['pm']
    N_tot = 0.0; reach = 0.0
    for s, cnt in zip(strata, counts):
        P = S.SCEN[s]
        gv = lambda k: (g[f'{s}.{k}'] if f'{s}.{k}' in g else np.full(n, P[k][0])) if k in P else np.zeros(n)
        M, f, phi, c, Y = gv('M'), gv('f'), gv('phi'), gv('c'), gv('Y')
        N = M + phi*f*H + c*H + Y
        if s in qual:                                   r = np.ones(n)
        elif s in ('death','disab_care','disab_other'): r = np.ones(n)
        elif s == 'injury_long':                        r = p5 + (1-p5)*pm
        else:                                           r = pm
        N_tot += cnt*N; reach += cnt*r*N
    return reach/N_tot

def spec_for(strata):
    sp = [('p5', 0.6, 1.0), ('H_u', 0., 1.), ('pm',)+S.GLOB['pm']]
    for s in strata:
        P = S.SCEN[s]
        for k in ('M','f','phi','c','Y'):
            if k in P and P[k][1] > P[k][0]: sp.append((f'{s}.{k}', *P[k]))
    return sp

def run(label, rows, gates, Nb=8192, seed=11):
    strata = [s for s,_ in rows]; counts = [c for _,c in rows]
    sp = spec_for(strata); names = [x[0] for x in sp]; k = len(names)
    lo = np.array([x[1] for x in sp]); hi = np.array([x[2] for x in sp])
    rg = np.random.default_rng(seed)
    A = lo + (hi-lo)*rg.random((Nb,k)); B = lo + (hi-lo)*rg.random((Nb,k))
    out = {}
    for gname in gates:
        q = QUAL_BY_GATE[gname]
        fA = model(A, names, strata, counts, q); fB = model(B, names, strata, counts, q)
        V = np.var(np.concatenate([fA,fB]))
        ST = {}
        for i in range(k):
            AB = A.copy(); AB[:, i] = B[:, i]
            fAB = model(AB, names, strata, counts, q)
            ST[names[i]] = float(np.mean((fA-fAB)**2)/(2*V)) if V > 1e-18 else 0.0
        y = np.concatenate([fA,fB])
        top = sorted(ST.items(), key=lambda t: -t[1])[:3]
        out[gname] = dict(crc=[float(np.percentile(y,5)), float(np.median(y)), float(np.percentile(y,95))],
                          sd=float(np.std(y)), ST_pm=round(ST.get('pm',0.0),3),
                          top=[(a, round(b,3)) for a,b in top])
        print(f"  {label:9s} {gname:10s} CRC [{out[gname]['crc'][0]:.3f}, {out[gname]['crc'][1]:.3f}, "
              f"{out[gname]['crc'][2]:.3f}]  sd {out[gname]['sd']:.3f}  S_T(pm) {out[gname]['ST_pm']:.3f}  "
              f"top {out[gname]['top'][0][0]}={out[gname]['top'][0][1]:.2f}")
    return out

print('Part A: dose-conditioned gate\n')
res = {}
res['polonium'] = run('Po-210', PO, ['treatment','reporting','1mSv','6mSv'])
print()
res['goiania'] = run('Goiania', GO, ['treatment','internal'])
print('\n  anthrax   no dose measurement exists; a dose-conditioned gate is not computable')
json.dump(res, open(_os.path.join(_R,'facts','facts_dose_gate.json'),'w'), indent=1)
