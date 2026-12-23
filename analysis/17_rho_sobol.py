"""S2 Part B: the exposure ratio as a Sobol input.

The two-stratum construction of W4 holds everything but rho fixed. Here rho joins the parameter
box, log-uniform over 0.3 to 3000, so the question becomes: across the plausible range of exposure
structures, what drives the ceiling?
"""
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import json, numpy as np, importlib.util as iu
spec = iu.spec_from_file_location('S',_os.path.join(_D,'13_sobol.py')); S = iu.module_from_spec(spec); spec.loader.exec_module(S)
STR = ['injury_long','exposed_monitored']

def build():
    sp = [('log_rho', np.log(0.3), np.log(3000.0)), ('p5', 0.6, 1.0), ('H_u', 0., 1.)]
    sp += [(k,)+v for k,v in S.GLOB.items()]
    for s in STR:
        P = S.SCEN[s]
        for k in ('M','f','phi','c','Y','T_hi'):
            if k in P and P[k][1] > P[k][0]: sp.append((f'{s}.{k}', *P[k]))
    return sp

def model(X, names):
    g = {n: X[:, i] for i, n in enumerate(names)}
    n = X.shape[0]
    rho = np.exp(g['log_rho'])
    H = S.H_SET[np.minimum((g['H_u']*4).astype(int), 3)]
    p5, pm = g['p5'], g['pm']
    pm_uk = g['lam']*pm; p13 = g['theta13']*p5
    out = {}
    tot = {'N':0.0,'jp':0.0,'kr':0.0,'ukt':0.0}
    for s, cnt in (('injury_long', np.ones(n)), ('exposed_monitored', rho)):
        P = S.SCEN[s]
        gv = lambda k: (g[f'{s}.{k}'] if f'{s}.{k}' in g else np.full(n, P[k][0])) if k in P else np.zeros(n)
        M, f, phi, c, Y = gv('M'), gv('f'), gv('phi'), gv('c'), gv('Y')
        N = M + phi*f*H + c*H + Y
        if s == 'injury_long':
            rj = np.ones(n); rk = p5 + (1-p5)*pm; rt = p13 + (1-p13)*pm_uk
        else:
            rj = np.zeros(n); rk = pm; rt = pm_uk
        tot['N'] += cnt*N; tot['jp'] += cnt*rj*N; tot['kr'] += cnt*rk*N; tot['ukt'] += cnt*rt*N
    return {k: tot[k]/tot['N'] for k in ('jp','kr','ukt')}

sp = build(); names=[x[0] for x in sp]; k=len(names)
lo=np.array([x[1] for x in sp]); hi=np.array([x[2] for x in sp])
rg=np.random.default_rng(23); Nb=8192
A=lo+(hi-lo)*rg.random((Nb,k)); B=lo+(hi-lo)*rg.random((Nb,k))
fA=model(A,names); fB=model(B,names)
S1={o:np.zeros(k) for o in fA}; ST={o:np.zeros(k) for o in fA}
for i in range(k):
    AB=A.copy(); AB[:,i]=B[:,i]; fAB=model(AB,names)
    for o in fA:
        V=np.var(np.concatenate([fA[o],fB[o]]))
        if V<1e-18: continue
        S1[o][i]=np.mean(fB[o]*(fAB[o]-fA[o]))/V
        ST[o][i]=np.mean((fA[o]-fAB[o])**2)/(2*V)
res={}
print(f"{'output':8s} {'sumS1':>6s}  top total-order indices")
for o in fA:
    order=np.argsort(-ST[o])
    top=[(names[j], round(float(ST[o][j]),3)) for j in order[:5] if ST[o][j]>0.01]
    res[o]=dict(sum_S1=float(S1[o].sum()), top=top,
                crc=[float(np.percentile(np.concatenate([fA[o],fB[o]]),q)) for q in (5,50,95)])
    print(f"{o:8s} {S1[o].sum():6.2f}  " + ', '.join(f'{a}={b}' for a,b in top))
json.dump(res, open(_os.path.join(_R,'facts','facts_rho_sobol.json'),'w'), indent=1)
