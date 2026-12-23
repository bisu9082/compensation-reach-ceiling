"""W3: Sobol global sensitivity analysis, replacing the partial rank correlation coefficients.

Outputs analysed, per incident:
  crc_jp, crc_kr, crc_ukt, crc_ukh : Compensation Reach Ceiling under each rule set
  slope_margin                     : e2 - s0, the analytic core of the equal-outlay comparison.
                                     s0 is the multiplier's marginal coverage per unit of outlay as
                                     alpha approaches 0; e2 is the itemised-claims design's coverage
                                     per added unit of outlay. The design ranking flips exactly when
                                     this margin changes sign, so P(margin > 0) is the decision-flip
                                     probability and needs no interpolation over the alpha grid.

Estimators: Saltelli sampling; first order by the Saltelli 2010 estimator, total order by Jansen.
Confidence: bootstrap over the sample index, 400 resamples.
Every parameter is injected, not drawn inside the model, so the indices are exact for the stated
parameter box rather than an approximation from a plain Monte Carlo sample.
"""
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import json, numpy as np, pandas as pd
from pathlib import Path

REP = Path(_R); OUT = Path(_R)/'facts'
W_KRW = 82_590_000/24; CAP_Y = 15_000_000/W_KRW; CAP_T = 50_000_000/W_KRW
WINDOW = 5; T_LO = 35/30; H_SET = np.array([1.,5.,10.,20.])
SCEN = {
 'death':           dict(M=(0.2,2.0), f=(0,0),      phi=(0,0),     c=(0,0),   Y=(0,0)),
 'disab_care':      dict(M=(3.0,8.0), f=(0.2,0.6),  phi=(1,1),     c=(6,12),  Y=(6,12)),
 'disab_other':     dict(M=(1.0,4.0), f=(0.1,0.4),  phi=(1,1),     c=(0,1),   Y=(3,9)),
 'injury_long':     dict(M=(0.3,2.0), f=(0.05,0.2), phi=(0.3,0.8), c=(0,0),   Y=(1,3), T_hi=(3,5)),
 'contam_internal': dict(M=(0.5,2.0), f=(0.1,0.3),  phi=(1,1),     c=(0,0),   Y=(1,3)),
 'injury_short':    dict(M=(0.02,0.2),f=(0.02,0.1), phi=(0.1,0.6), c=(0,0),   Y=(0,0.5)),
 'contam_external': dict(M=(0.005,0.05),f=(0.01,0.05),phi=(0.05,0.3),c=(0,0), Y=(0,0.1)),
 'contam_clothing': dict(M=(0.005,0.05),f=(0.01,0.05),phi=(0.05,0.3),c=(0,0), Y=(0,0.1)),
 'exposed_pep':     dict(M=(0.01,0.1), f=(0.01,0.05),phi=(0.1,0.5), c=(0,0),  Y=(0,0.25)),
 'exposed_monitored':dict(M=(0.01,0.1),f=(0.01,0.05),phi=(0.1,0.5), c=(0,0),  Y=(0,0.25)),
}
CONSOL = {'death':(24,48), 'disab_care':(32,40), 'disab_other':(4,28)}
P5 = {'boston':(10/69,1.0),'tokyo':(0.6,1.0),'anthrax':(0.6,1.0),'goiania':(0.6,1.0),'salisbury':(0.6,1.0)}
EXPOSED = ('exposed_pep','exposed_monitored','contam_external','contam_clothing','contam_internal')
GLOB = dict(pm=(0.0,0.2), tau=(0.4,0.9), a=(0.02,0.3), delta=(0.0,0.15), eps=(0.0,0.2), iota=(0.0,0.3),
            theta13=(0.2,0.8), theta28=(0.3,0.9), lam=(0.3,1.0),
            g28_disab_other=(0.6,1.0), g28_mental=(0.0,0.2))
ALPHA1 = 0.05   # first step of the multiplier grid, linspace(0, 2, 41)

def build_spec(inc, strata):
    """Ordered list of (name, lo, hi). Degenerate ranges are constants and are left out."""
    sp = [('p5',)+P5.get(inc,(0.,1.)), ('H_u', 0., 1.)]
    if any(s in ('exposed_pep','contam_internal') for s in strata): sp.append(('incl_u', 0., 1.))
    sp += [(k,)+v for k,v in GLOB.items()]
    for s in strata:
        P = SCEN[s]
        for key in ('M','f','phi','c','Y','T_hi'):
            if key in P and P[key][1] > P[key][0]: sp.append((f'{s}.{key}', *P[key]))
        if s in CONSOL: sp.append((f'{s}.consol', *CONSOL[s]))
    return sp

def model(X, names, strata, counts):
    g = {n: X[:, i] for i, n in enumerate(names)}
    def p(nm, dflt):
        return g[nm] if nm in g else np.full(X.shape[0], dflt)
    n = X.shape[0]
    p5 = g['p5']; H = H_SET[np.minimum((g['H_u']*4).astype(int), 3)]
    incl = (g['incl_u'] < 0.5) if 'incl_u' in g else np.zeros(n, bool)
    pm = g['pm']; pm_uk = g['lam']*pm; p13 = g['theta13']*p5
    tau, a, dl, ep, io = g['tau'], g['a'], g['delta'], g['eps'], g['iota']
    T = dict(N=0., Nr_jp=0., Nr_kr=0., Nr_ukt=0., Nr_ukh=0., B0=0., cov0=0.,
             cA0=0., cA1=0., pA0=0., pA1=0., D2p=0., D2c=0., D2a=0.)
    for s, cnt in zip(strata, counts):
        P = SCEN[s]
        gv = lambda k: p(f'{s}.{k}', P[k][0]) if k in P else np.zeros(n)
        M, f, phi, c, Y = gv('M'), gv('f'), gv('phi'), gv('c'), gv('Y')
        T_hi = p(f'{s}.T_hi', 0.0) if 'T_hi' in P else np.zeros(n)
        N = M + phi*f*H + c*H + Y
        yrs = np.minimum(H, WINDOW)
        med = np.minimum(M + phi*f, CAP_Y) + np.minimum(phi*f, CAP_Y)*np.maximum(yrs-1, 0)
        med = np.minimum(np.minimum(med, CAP_T), M + phi*f*yrs)
        if s in CONSOL:
            consol = p(f'{s}.consol', CONSOL[s][0])
            b = (np.zeros(n) if s == 'death' else med) + consol
        else:
            consol = np.where(T_hi > 2, (np.minimum(T_hi,40)**2 - 4)/(2*np.maximum(T_hi-T_LO,1e-9)), 0.0)
            b = med + consol
        b_cov = b
        # reach shares
        if s in ('death','disab_care','disab_other'):
            r_jp = r_kr = np.ones(n)
        elif s == 'injury_long':
            r_jp = np.ones(n); r_kr = p5 + (1-p5)*pm
        elif s == 'injury_short':
            r_jp = np.ones(n); r_kr = pm
        elif s in ('exposed_pep','contam_internal'):
            r_jp = incl.astype(float); r_kr = np.where(incl, 1.0, pm)
        else:
            r_jp = np.zeros(n); r_kr = pm
        if s == 'death':                     r_ukt, r_ukh = np.ones(n), np.ones(n)
        elif s == 'disab_care':              r_ukt, r_ukh = np.ones(n), np.ones(n)
        elif s == 'disab_other':             r_ukt, r_ukh = np.ones(n), g['g28_disab_other']
        elif s == 'injury_long':
            r_ukt = p13 + (1-p13)*pm_uk
            r_ukh = p13*g['theta28'] + (1-p13)*pm_uk*g['g28_mental']
        else:
            r_ukt = pm_uk; r_ukh = pm_uk*g['g28_mental']
        T['N'] += cnt*N
        T['Nr_jp'] += cnt*r_jp*N; T['Nr_kr'] += cnt*r_kr*N
        T['Nr_ukt'] += cnt*r_ukt*N; T['Nr_ukh'] += cnt*r_ukh*N
        # Korea status quo and the equal-outlay comparison
        k_r = cnt*r_kr; k_u = cnt*(1-r_kr)
        cov_r = np.minimum(b_cov, N)
        T['B0'] += k_r*b; T['cov0'] += k_r*cov_r
        for j, al in ((0, 0.0), (1, ALPHA1)):
            sc = 1.0 if s == 'death' else (1+al)
            T[f'cA{j}'] += k_r*np.minimum(sc*b_cov, N); T[f'pA{j}'] += k_r*sc*b
        gap_r = np.maximum(N-cov_r, 0); tk = tau*(1-dl); pf = 1+ep
        T['D2p'] += k_r*(b + pf*tk*gap_r) + k_u*pf*tk*N*(1+io)
        T['D2c'] += k_r*(cov_r + tk*gap_r) + k_u*tk*N
        T['D2a'] += a*tau*(k_r*(gap_r > 0) + k_u*(1+io))
    N = T['N']
    s0 = (T['cA1']-T['cA0'])/np.maximum(T['pA1']-T['pA0'], 1e-12)
    G2 = T['D2p']+T['D2a']; B0 = np.maximum(T['B0'], 1e-9)
    e2 = (T['D2c']-T['cov0'])/np.maximum(G2-T['B0'], 1e-12)
    return dict(crc_jp=T['Nr_jp']/N, crc_kr=T['Nr_kr']/N, crc_ukt=T['Nr_ukt']/N,
                crc_ukh=T['Nr_ukh']/N, slope_margin=e2-s0)

def sobol(inc, strata, counts, Nbase=8192, seed=7, nboot=400):
    sp = build_spec(inc, strata); names = [x[0] for x in sp]; k = len(names)
    lo = np.array([x[1] for x in sp]); hi = np.array([x[2] for x in sp])
    rg = np.random.default_rng(seed)
    A = lo + (hi-lo)*rg.random((Nbase, k)); B = lo + (hi-lo)*rg.random((Nbase, k))
    fA = model(A, names, strata, counts); fB = model(B, names, strata, counts)
    outs = list(fA)
    S1 = {o: np.zeros(k) for o in outs}; ST = {o: np.zeros(k) for o in outs}
    S1c = {o: np.zeros((k,2)) for o in outs}; STc = {o: np.zeros((k,2)) for o in outs}
    bidx = rg.integers(0, Nbase, (nboot, Nbase))
    for i in range(k):
        AB = A.copy(); AB[:, i] = B[:, i]
        fAB = model(AB, names, strata, counts)
        for o in outs:
            a_, b_, ab = fA[o], fB[o], fAB[o]
            V = np.var(np.concatenate([a_, b_]))
            if V < 1e-18: continue
            s1 = np.mean(b_*(ab-a_))/V
            st = np.mean((a_-ab)**2)/(2*V)
            S1[o][i] = s1; ST[o][i] = st
            bs1 = np.array([np.mean(b_[j]*(ab[j]-a_[j]))/V for j in bidx])
            bst = np.array([np.mean((a_[j]-ab[j])**2)/(2*V) for j in bidx])
            S1c[o][i] = np.percentile(bs1, [2.5, 97.5]); STc[o][i] = np.percentile(bst, [2.5, 97.5])
    res = {}
    for o in outs:
        y = np.concatenate([fA[o], fB[o]])
        order = np.argsort(-ST[o])
        res[o] = dict(mean=float(np.mean(y)), sd=float(np.std(y)),
                      p_positive=float(np.mean(y > 0)),
                      sum_S1=float(S1[o].sum()),
                      full=[dict(input=names[j], S1=round(float(S1[o][j]),4),
                                ST=round(float(ST[o][j]),4),
                                ST_ci=[round(float(x),4) for x in STc[o][j]])
                           for j in order])
    res['_n_params'] = k; res['_params'] = names
    return res

if __name__ == '__main__':
    df = pd.read_csv(REP/'data/raw/incident_strata.csv')
    allr = {}
    for inc, d in df.groupby('incident', sort=False):
        strata = list(d.stratum); counts = list(d.n.astype(float))
        allr[inc] = sobol(inc, strata, counts)
        print(f"=== {inc}  ({allr[inc]['_n_params']} parameters) ===")
        for o in ('crc_kr','crc_ukt','slope_margin'):
            r = allr[inc][o]
            top = ', '.join(f"{t['input']} ST={t['ST']:.2f}" for t in r['full'][:4])
            print(f"  {o:13s} sumS1={r['sum_S1']:.2f}  {top}")
    json.dump(allr, open(OUT/'facts_sobol.json','w'), indent=1)
    print('\nwrote facts_sobol.json')
