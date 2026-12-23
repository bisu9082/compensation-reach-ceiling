"""Eligibility-gate replay and scenario simulation.

Replays documented victim structures of five CBRN incidents (and one conventional
comparator) through the health-cost provisions of Korea's Anti-Terrorism Act
(Enforcement Decree arts. 35-37; Enforcement Rule art. 7) and compares three
benefit designs. Victim COUNTS are transcribed from sources (data/raw). Per-person
COSTS are scenario assumptions drawn from stated ranges (SCENARIO table below);
intervals reported are scenario intervals, not statistical confidence intervals.
All money is in units of W = one month of the statutory average wage.
"""
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import json, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261116)
NDRAW = 10_000

# ---- Statutory parameters (Korea) -------------------------------------------
W_KRW = 82_590_000 / 24            # monthly average wage, 1H 2026 (~KRW 3.44m; Ministry of Justice press release 2026-03-10)
CAP_Y = 15_000_000 / W_KRW         # Enforcement Rule art.7(3): KRW 15m per year
CAP_T = 50_000_000 / W_KRW         # KRW 50m in total
WINDOW = 5                         # years after incident

# ---- Scenario ranges (uniform), units W or months of W ----------------------
# M: acute out-of-pocket medical; f: follow-up cost per year for those needing it;
# phi: share needing follow-up; c: care cost per year; Y: income lost (months)
# T: certified treatment period in months (serious-injury consolation, Enforcement Rule art. 13); 0 where not listed
SCENARIO = {
 'death':           dict(M=(0.2,2.0), f=(0,0),      phi=(0,0),     c=(0,0),   Y=(0,0)),
 'disab_care':      dict(M=(3.0,8.0), f=(0.2,0.6),  phi=(1,1),     c=(6,12),  Y=(6,12)),
 'disab_other':     dict(M=(1.0,4.0), f=(0.1,0.4),  phi=(1,1),     c=(0,1),   Y=(3,9)),
 'injury_long':     dict(M=(0.3,2.0), f=(0.05,0.2), phi=(0.3,0.8), c=(0,0),   Y=(1,3),   T_hi=(3,5)),
 'contam_internal': dict(M=(0.5,2.0), f=(0.1,0.3),  phi=(1,1),     c=(0,0),   Y=(1,3)),   # no serious-injury consolation: decorporation without clinical injury
 'injury_short':    dict(M=(0.02,0.2),f=(0.02,0.1), phi=(0.1,0.6), c=(0,0),   Y=(0,0.5)),
 'contam_external': dict(M=(0.005,0.05),f=(0.01,0.05),phi=(0.05,0.3),c=(0,0), Y=(0,0.1)),
 'contam_clothing': dict(M=(0.005,0.05),f=(0.01,0.05),phi=(0.05,0.3),c=(0,0), Y=(0,0.1)),
 'exposed_pep':     dict(M=(0.01,0.1), f=(0.01,0.05),phi=(0.1,0.5), c=(0,0),   Y=(0,0.25)),
 'exposed_monitored':dict(M=(0.01,0.1),f=(0.01,0.05),phi=(0.1,0.5), c=(0,0),   Y=(0,0.25)),
}
CONSOL = {'death': (24, 48), 'disab_care': (32, 40), 'disab_other': (4, 28)}  # months of W
DESIGN = dict(tau=(0.4, 0.9), tau_reg=(0.5, 1.0), a=(0.02, 0.3), r=(0.005, 0.05),
              delta=(0.0, 0.15),   # wrongful denial: share of valid claims refused
              eps=(0.0, 0.2),      # overpayment: claims paid at (1+eps) x verified unmet need (assessment error)
              iota=(0.0, 0.3),     # inclusion error: payments to claimants outside the documented list, as a share of payments to excluded documented claimants
              eta=(0.5, 0.8),      # employment share among exposed persons (used only when EMPLOY is True)
              c_out=(0.02, 0.2),   # outreach cost per documented exposed person, W (used only when OUTREACH is True)
              pi_inj=(0.3, 0.9),   # committee exception (Rule art. 7(4)): approval probability for injured claimants below five weeks
              pi_exp=(0.0, 0.3))   # committee exception: approval probability for exposed claimants without clinical injury   # outreach cost per documented exposed person, W (used only when OUTREACH is True)
PI_FIXED = None   # (pi_inj, pi_exp): fix committee-exception approval probabilities
PM = (0.0, 0.2)   # share of otherwise-excluded persons reaching >=5 weeks of (mental-health) treatment
P5_PRIOR = {'boston': (10/69, 1.0),     # One Fund: 10 of 69 hospitalised >=32 nights; outpatient continuation may add up to all
            'tokyo': (0.6, 1.0),         # NPA stratum = outpatient treatment >=1 month (4.3 weeks) vs 5-week gate
            'anthrax': (0.6, 1.0),       # surviving cases: inhalational survivors hospitalised; cutaneous cases given 60-day antibiotic courses
            'goiania': (0.6, 1.0),       # hospitalised survivors (radiation injury)
            'salisbury': (0.6, 1.0)}     # hospitalised survivors (nerve-agent poisoning)
H_SET = np.array([1, 5, 10, 20])
T_LO = 35 / 30                   # five weeks in months: lower end of certified treatment for persons who pass the gate
# sensitivity switches (main run: defaults)
PUBLIC_EXPOSED = False   # True: prophylaxis/monitoring of exposed strata funded by other public payers (removed from need)
CONSOL_COUNTED = True    # False: consolation is paid but not counted against health-cost need
CONSOL_FUNGIBLE = True   # False: no consolation (death, disability or serious injury) counted against health-cost need
PM_FIXED = None          # float: fix the mental-health pass share
TAU_FIXED = None         # float: fix claim and registry take-up at the same value
MULT_DEATH = False       # True: the multiplier also scales survivor (death) consolation (v3 definition); main: health-related payments only
RHO_EXPOSED = 1.0        # selective take-up: claim/registry take-up of exposed-without-injury strata = RHO x tau
KAPPA = 1.0              # need-selective take-up: claimants recover KAPPA x the take-up share of unmet need, admin counts all claimants
PM_EXPOSED = None        # float: mental-health pass share applied to exposed-without-injury strata only (others keep pm)
COLLECT = None           # dict: when set, simulate() records per-draw inputs for global sensitivity analysis
ERRORS = True            # targeting errors in claims designs (delta, eps, iota); False reproduces perfect targeting
EMPLOY = False           # True: income loss of exposed strata scaled by employment share eta
OUTREACH = False         # True: outreach multiplies exposed claim take-up by OUT_MULT (cap 1) at cost c_out per documented exposed person
OUT_MULT = 56 / 23       # Alvidrez et al. (2008): 56% of outreach-arm victims applied vs 23% in usual care
EXPOSED = ('exposed_pep', 'exposed_monitored', 'contam_external', 'contam_clothing', 'contam_internal')

DIST = 'uniform'          # 'triangular': every range drawn from a symmetric triangular distribution (mode at midpoint)
def U(lo, hi, n):
    if DIST == 'triangular' and hi > lo: return rng.triangular(lo, (lo + hi) / 2, hi, n)
    return rng.uniform(lo, hi, n)

def draw_globals(n):
    g = {k: U(*v, n) for k, v in DESIGN.items()}
    g['H'] = rng.choice(H_SET, n)
    g['inclusive_pep'] = rng.random(n) < 0.5          # does prophylaxis/decorporation without injury count as treatment?
    g['pm'] = U(*PM, n) if PM_FIXED is None else np.full(n, float(PM_FIXED))
    if PI_FIXED is not None:
        g['pi_inj'] = np.full(n, float(PI_FIXED[0])); g['pi_exp'] = np.full(n, float(PI_FIXED[1]))
    if TAU_FIXED is not None:
        g['tau'] = np.full(n, float(TAU_FIXED)); g['tau_reg'] = np.full(n, float(TAU_FIXED))
    return g

def reach_share(stratum, p5, inclusive, pm):
    if PM_EXPOSED is not None and stratum in EXPOSED: pm = np.full_like(p5, float(PM_EXPOSED))
    """Share of persons in a stratum who pass a gate: consolation, or physical/mental harm needing >=5 weeks of treatment.
    Prophylaxis (anthrax) and decorporation (Goiania internal contamination) are coded alike: they count as
    treatment only under the inclusive legal reading; otherwise a share pm passes via mental-health treatment."""
    if stratum in ('death', 'disab_care', 'disab_other'): return np.ones_like(p5)
    if stratum == 'injury_long': return p5 + (1 - p5) * pm
    if stratum in ('exposed_pep', 'contam_internal'): return np.where(inclusive, 1.0, pm)
    return pm * np.ones_like(p5)

def simulate(df_inc, g, alphas, p5_prior=None):
    n = len(g['H']); H = g['H']
    p5 = U(*(p5_prior or P5_PRIOR.get(df_inc.incident.iloc[0], (0, 1))), n)   # share of 'injury_long' treated >= 5 weeks
    if COLLECT is not None: COLLECT['p5'] = p5
    tot = dict(N=0, B0=0, cov0=0, N_reached=0, persons=0, unreached=0,
               D2_pay=0, D2_cov=0, D2_adm=0, D3_pay=0, D3_cov=0, D3_adm=0, D4_pay=0, D4_cov=0, D4_adm=0, D2a_pay=0, D2a_cov=0, D2a_adm=0, D2b_pay=0, D2b_cov=0, D2b_adm=0, D2_claimants=0)
    covA = np.zeros((len(alphas), n)); payA = np.zeros((len(alphas), n)); leakA = np.zeros((len(alphas), n))
    covC = np.zeros((len(alphas), n)); payC = np.zeros((len(alphas), n)); admC = np.zeros(n)   # committee exception + multiplier
    tot['pay_nd1'] = 0; tot['leak_nd1'] = 0
    for _, row in df_inc.iterrows():
        s, cnt = row.stratum, row.n; P = SCENARIO[s]
        M = U(*P['M'], n); f = U(*P['f'], n); phi = U(*P['phi'], n); c = U(*P['c'], n); Y = U(*P['Y'], n)
        T_hi = U(*P['T_hi'], n) if 'T_hi' in P else np.zeros(n)   # upper end of the stratum's certified treatment period (months)
        if COLLECT is not None:
            for nm, arr in (('M', M), ('f', f), ('phi', phi), ('c', c), ('Y', Y), ('T_hi', T_hi)):
                if np.ptp(arr) > 0: COLLECT[f'{s}.{nm}'] = arr
        rho = RHO_EXPOSED if s in EXPOSED else 1.0
        tau = g['tau'] * rho; tau_reg = g['tau_reg'] * rho
        out_cost = np.zeros(n)
        if OUTREACH and s in EXPOSED:
            tau = np.minimum(tau * OUT_MULT, 1.0); tau_reg = np.minimum(tau_reg * OUT_MULT, 1.0); out_cost = g['c_out'] * cnt
        if EMPLOY and s in EXPOSED: Y = Y * g['eta']
        dl, ep, io = (g['delta'], g['eps'], g['iota']) if ERRORS else (0 * g['delta'], 0 * g['eps'], 0 * g['iota'])
        if PUBLIC_EXPOSED and s in ('exposed_pep', 'exposed_monitored', 'contam_external', 'contam_clothing'):
            M = M * 0; f = f * 0
        F_tot = phi * f * H; C_tot = c * H
        N = M + F_tot + C_tot + Y
        # baseline medical support for a gate-passer (care excluded; 5-year window; caps)
        yrs = np.minimum(H, WINDOW)
        med = np.minimum(M + phi * f, CAP_Y) + np.minimum(phi * f, CAP_Y) * np.maximum(yrs - 1, 0)
        med = np.minimum(np.minimum(med, CAP_T), M + phi * f * yrs)
        if s in CONSOL:
            consol = U(*CONSOL[s], n)
            if COLLECT is not None: COLLECT[f'{s}.consol'] = consol
            if not CONSOL_FUNGIBLE: consol = consol * 0
            b_reached = (np.zeros(n) if s == 'death' else med) + consol   # consolation is fungible cash
            b_cov = b_reached if CONSOL_COUNTED else b_reached - consol
        else:
            # serious-injury consolation: certified treatment months when >= 2 (art. 13; cap 40), averaged over persons
            # whose treatment period is uniform on [T_LO, T_hi]: E[T 1(T>=2)] = (T_hi^2 - 4) / (2 (T_hi - T_LO))
            consol = np.where(T_hi > 2, (np.minimum(T_hi, 40) ** 2 - 4) / (2 * np.maximum(T_hi - T_LO, 1e-9)), 0.0)
            if not CONSOL_FUNGIBLE: consol = consol * 0
            b_reached = med + consol
            b_cov = b_reached if CONSOL_COUNTED else med
        rs = reach_share(s, p5, g['inclusive_pep'], g['pm'])
        k_r, k_u = cnt * rs, cnt * (1 - rs)
        cov_r = np.minimum(b_cov, N)
        tot['N'] += cnt * N; tot['B0'] += k_r * b_reached; tot['cov0'] += k_r * cov_r
        tot['N_reached'] += k_r * N; tot['persons'] += cnt; tot['unreached'] += k_u
        dl_, ep_, io_ = (g['delta'], g['eps'], g['iota']) if ERRORS else (0 * g['delta'], 0 * g['eps'], 0 * g['iota'])
        ce_share = tau * KAPPA * (1 - dl_) * (g['pi_exp'] if s in EXPOSED else g['pi_inj'])   # excluded persons approved case by case
        admC += g['a'] * tau * k_u * (1 + io_) + out_cost
        for j, al in enumerate(alphas):
            sc = 1.0 if (s == 'death' and not MULT_DEATH) else (1 + al)
            b = sc * b_reached
            covA[j] += k_r * np.minimum(sc * b_cov, N); payA[j] += k_r * b; leakA[j] += k_r * np.maximum(b - N, 0)
            covC[j] += k_r * np.minimum(sc * b_cov, N) + k_u * ce_share * np.minimum(sc * med, N)
            payC[j] += k_r * b + k_u * ce_share * sc * med * (1 + ep_) * (1 + io_)
            if al == 1.0 and s != 'death':
                tot['pay_nd1'] += k_r * b; tot['leak_nd1'] += k_r * np.maximum(b - N, 0)
        # D2 itemised: baseline + claims for unmet verified items, take-up tau, admin a per claimant
        gap_r = np.maximum(N - cov_r, 0); gap_u = N
        tk = tau * KAPPA * (1 - dl)          # share of unmet need actually reimbursed
        pf = (1 + ep)                        # payment per unit of reimbursed need
        tot['D2_pay'] += k_r * (b_reached + pf * tk * gap_r) + k_u * pf * tk * gap_u * (1 + io)
        tot['D2_cov'] += k_r * (cov_r + tk * gap_r) + k_u * tk * gap_u
        tot['D2_adm'] += g['a'] * tau * (k_r * (gap_r > 0) + k_u * (1 + io)) + out_cost
        tot['D2_claimants'] += tau * (k_r * (gap_r > 0) + k_u * (1 + io))
        # D3 hybrid: automatic surveillance registry (F, any horizon) + itemised claims for care & gated acute costs
        F_unpaid_r = np.maximum(F_tot - np.maximum(med - M, 0), 0)
        reg_r = tau_reg * F_unpaid_r; reg_u = tau_reg * F_tot
        rest_r = np.maximum(N - cov_r - F_unpaid_r, 0); rest_u = M + C_tot + Y
        tot['D3_pay'] += k_r * (b_reached + reg_r + pf * tk * rest_r) + k_u * (reg_u + pf * tk * rest_u * (1 + io))
        tot['D3_cov'] += k_r * np.minimum(cov_r + reg_r + tk * rest_r, N) + k_u * np.minimum(reg_u + tk * rest_u, N)
        tot['D3_adm'] += g['r'] * H * cnt * tau_reg * (phi > 0) + g['a'] * tau * (k_r * (rest_r > 0) + k_u * (rest_u > 0) * (1 + io)) + out_cost   # registry admin per enrollee-year
        # D4 registry only: status quo + automatic follow-up registry for all documented persons; gates otherwise unchanged
        tot['D4_pay'] += k_r * (b_reached + reg_r) + k_u * reg_u
        tot['D4_cov'] += k_r * np.minimum(cov_r + reg_r, N) + k_u * np.minimum(reg_u, N)
        tot['D4_adm'] += g['r'] * H * cnt * tau_reg * (phi > 0)
        # D2a gate only: documented persons who fail the five-week gate may claim the same reimbursable medical
        # costs as gate-passers (caps, five-year window and care exclusion kept); take-up tau, admin a
        tot['D2a_pay'] += k_r * b_reached + k_u * pf * tk * med * (1 + io)
        tot['D2a_cov'] += k_r * cov_r + k_u * tk * np.minimum(med, N)
        tot['D2a_adm'] += g['a'] * tau * k_u * (1 + io) + out_cost
        # D2b: D2a plus income lost during treatment or prophylaxis for documented persons who fail the gate
        tot['D2b_pay'] += k_r * b_reached + k_u * pf * tk * (med + Y) * (1 + io)
        tot['D2b_cov'] += k_r * cov_r + k_u * tk * np.minimum(med + Y, N)
        tot['D2b_adm'] += g['a'] * tau * k_u * (1 + io) + out_cost
    tot['covC'] = covC; tot['payC'] = payC + admC; tot['admC'] = admC
    return tot, covA, payA, leakA

def q(x): return [float(np.percentile(x, 5)), float(np.median(x)), float(np.percentile(x, 95))]

def main():
    df = pd.read_csv(ROOT / 'data/raw/incident_strata.csv')
    alphas = np.concatenate([np.linspace(0, 2, 41), np.linspace(2.5, 50, 96)])
    facts, curves = {'W_KRW': W_KRW, 'CAP_Y_W': CAP_Y, 'CAP_T_W': CAP_T, 'NDRAW': NDRAW, 'seed': 20261116}, {}
    g = draw_globals(NDRAW)
    base = {}
    # take-up shake (administrative-burden channel): rerun with low take-up, same seeds for other draws
    takeup = {}
    for lab_, (t_lo, t_hi, r_lo, r_hi) in {'low': (0.1, 0.3, 0.2, 0.5), 'very_low': (0.05, 0.15, 0.1, 0.25)}.items():
        g2 = dict(g); g2['tau'] = np.random.default_rng(7).uniform(t_lo, t_hi, NDRAW); g2['tau_reg'] = np.random.default_rng(8).uniform(r_lo, r_hi, NDRAW)
        for inc, d in df.groupby('incident', sort=False):
            st = np.random.get_state()
            tot2, cA, pA, _ = simulate(d, g2, alphas)
            N2 = tot2['N']; G = tot2['D3_pay'] + tot2['D3_adm']
            ce = np.array([np.interp(G[i], pA[:, i], cA[:, i] / N2[i]) for i in range(NDRAW)])
            takeup.setdefault(inc, {})[lab_] = float(np.mean(tot2['D3_cov'] / N2 > ce))
            if inc == 'anthrax':
                takeup[inc][lab_ + '_strict'] = float(np.mean((tot2['D3_cov'] / N2 > ce)[~g['inclusive_pep']]))
    global rng
    rng = np.random.default_rng(20261116); g = draw_globals(NDRAW)
    for inc, d in df.groupby('incident', sort=False):
        tot, covA, payA, leakA = simulate(d, g, alphas)
        N = tot['N']; cov0 = tot['cov0'] / N; ceil = tot['N_reached'] / N
        covA_r = covA / N
        def alpha_star(target):
            ok = covA_r >= target
            idx = np.where(ok.any(0), ok.argmax(0), -1)
            return np.where(idx >= 0, alphas[np.maximum(idx, 0)], np.inf)
        a60, a80 = alpha_star(0.6), alpha_star(0.8)
        # equal-outlay comparison: multiplier spending the same as D3 (incl. admin)
        G3 = tot['D3_pay'] + tot['D3_adm']
        # competing explanation: administrative economy of automatic multipliers -> inflate D3 admin cost
        adm_scale = {}
        for k in (1, 5, 10, 20, 50):
            G3k = tot['D3_pay'] + k * tot['D3_adm']
            ce = np.array([np.interp(G3k[i], payA[:, i], covA[:, i] / N[i]) for i in range(NDRAW)])
            adm_scale[k] = float(np.mean(tot['D3_cov'] / N > ce))
        cov_eq = np.array([np.interp(G3[i], payA[:, i], covA_r[:, i]) for i in range(NDRAW)])
        d3_cov = tot['D3_cov'] / N; d2_cov = tot['D2_cov'] / N; d4_cov = tot['D4_cov'] / N
        G2 = tot['D2_pay'] + tot['D2_adm']; G4 = tot['D4_pay'] + tot['D4_adm']; G2a = tot['D2a_pay'] + tot['D2a_adm']
        d2a_cov = tot['D2a_cov'] / N; d2b_cov = tot['D2b_cov'] / N; G2b = tot['D2b_pay'] + tot['D2b_adm']
        cov_eq2b = np.array([np.interp(G2b[i], payA[:, i], covA_r[:, i]) for i in range(NDRAW)])
        cov_eq2a = np.array([np.interp(G2a[i], payA[:, i], covA_r[:, i]) for i in range(NDRAW)])
        cov_eq2 = np.array([np.interp(G2[i], payA[:, i], covA_r[:, i]) for i in range(NDRAW)])
        cov_eq4 = np.array([np.interp(G4[i], payA[:, i], covA_r[:, i]) for i in range(NDRAW)])
        covC_r = tot['covC'] / N; payC_ = tot['payC']
        ceC2 = np.array([np.interp(G2[i], payC_[:, i], covC_r[:, i]) for i in range(NDRAW)])
        ceC2b = np.array([np.interp(G2b[i], payC_[:, i], covC_r[:, i]) for i in range(NDRAW)])
        ce_over = payC_[0] > G2   # committee exception alone already costs more than D2
        B0 = np.maximum(tot['B0'], 1e-9)
        cov_a1 = covA_r[20]; G1 = payA[20]   # alpha = 1
        def eff(cov, G): return (cov - cov0) / np.maximum((G - tot['B0']) / B0, 1e-9)   # coverage points per status-quo outlay unit
        exposed_strata = EXPOSED
        exp_share = float(d[d.stratum.isin(exposed_strata)].n.sum() / d.n.sum())
        # break-even admin cost per claimant at which D3 no longer beats multiplier (competing explanation)
        unreached_share = tot['unreached'] / tot['persons']
        r = dict(label=d.label.iloc[0], agent=d.agent_class.iloc[0], persons=int(tot['persons']),
                 unreached_lb=None, unreached_ub=None,
                 unreached_share=q(unreached_share), coverage_status_quo=q(cov0), ceiling=q(ceil),
                 p_ceiling_below_80=float(np.mean(ceil < 0.8)), p_ceiling_below_60=float(np.mean(ceil < 0.6)),
                 alpha60_finite_share=float(np.mean(np.isfinite(a60))), alpha80_finite_share=float(np.mean(np.isfinite(a80))),
                 alpha60_median_if_finite=float(np.median(a60[np.isfinite(a60)])) if np.isfinite(a60).any() else None,
                 beyond_need_share_at_alpha1=q(leakA[20] / np.maximum(payA[20], 1e-9)),
                 beyond_need_share_at_alpha1_excl_death=q(tot['leak_nd1'] / np.maximum(tot['pay_nd1'], 1e-9)),
                 D2_cov=q(d2_cov), D3_cov=q(d3_cov), D1_cov_at_D3_outlay=q(cov_eq),
                 p_D3_beats_D1_equal_outlay=float(np.mean(d3_cov > cov_eq)),
                 D3_outlay_over_B0=q(G3 / np.maximum(tot['B0'], 1e-9)),
                 D3_outlay_KRWbn=q(G3 * W_KRW / 1e9), B0_KRWbn=q(tot['B0'] * W_KRW / 1e9),
                 need_KRWbn=q(N * W_KRW / 1e9))
        # by horizon
        r['exposed_uninjured_share'] = exp_share
        r['D4_cov'] = q(d4_cov); r['D2_outlay_over_B0'] = q(G2 / B0); r['D4_outlay_over_B0'] = q(G4 / B0)
        r['D1_cov_at_D2_outlay'] = q(cov_eq2); r['D1_cov_at_D4_outlay'] = q(cov_eq4)
        r['p_D2_beats_D1_equal_outlay'] = float(np.mean(d2_cov > cov_eq2))
        r['p_D4_beats_D1_equal_outlay'] = float(np.mean(d4_cov > cov_eq4))
        stC = ~g['inclusive_pep'] if inc in ('anthrax', 'goiania') else np.ones(NDRAW, bool)
        r['CE_cov_at_D2_outlay'] = q(ceC2[stC]); r['p_D2_beats_CE'] = float(np.mean((d2_cov > ceC2)[stC]))
        r['p_D2b_beats_CE'] = float(np.mean((d2b_cov > ceC2b)[stC])); r['CE_cov_alone'] = q((covC_r[0])[stC])
        r['p_CE_alone_exceeds_D2_outlay'] = float(np.mean(ce_over[stC]))
        r['CE_gain_over_D1'] = q((ceC2 - cov_eq2)[stC])
        r['p_D2_beats_best_of_D1_CE'] = float(np.mean((d2_cov > np.maximum(ceC2, cov_eq2))[stC]))
        r['p_CE_above_ceiling'] = float(np.mean((ceC2 > ceil)[stC]))
        if inc in ('anthrax', 'goiania'):
            r['p_D2_beats_CE_inclusive'] = float(np.mean((d2_cov > ceC2)[g['inclusive_pep']]))
            r['p_D2_beats_CE_strict'] = r['p_D2_beats_CE']
        r['p_D3_beats_D2'] = float(np.mean(d3_cov > d2_cov))
        r['D3_minus_D2'] = q(d3_cov - d2_cov); r['D2_minus_D1eq2'] = q(d2_cov - cov_eq2); r['D4_minus_cov0'] = q(d4_cov - cov0)
        r['gain_D3_over_D1eq'] = q(d3_cov - cov_eq)
        r['eff_D1_alpha1'] = q(eff(cov_a1, G1)); r['eff_D2'] = q(eff(d2_cov, G2)); r['eff_D3'] = q(eff(d3_cov, G3)); r['eff_D4'] = q(eff(d4_cov, G4))
        r['D2a_cov'] = q(d2a_cov); r['D1_cov_at_D2a_outlay'] = q(cov_eq2a); r['p_D2a_beats_D1_equal_outlay'] = float(np.mean(d2a_cov > cov_eq2a))
        r['D2a_outlay_over_B0'] = q(G2a / B0)
        r['gate_share_of_D2_gain'] = q((d2a_cov - cov0) / np.maximum(d2_cov - cov0, 1e-9))
        # --- analytic structure of the equal-outlay comparison (v4) ---
        s0 = (covA[1] - covA[0]) / np.maximum(payA[1] - payA[0], 1e-12)          # multiplier's marginal coverage per W at alpha -> 0
        e2 = (tot['D2_cov'] - tot['cov0']) / np.maximum(G2 - tot['B0'], 1e-12)     # D2 coverage per added W (independent of tau)
        e2a = (tot['D2a_cov'] - tot['cov0']) / np.maximum(G2a - tot['B0'], 1e-12)
        r['mult_initial_slope'] = q(s0); r['D2_slope'] = q(e2); r['D2a_slope'] = q(e2a)
        r['p_D2_slope_above_mult_initial'] = float(np.mean(e2 > s0)); r['p_D2a_slope_above_mult_initial'] = float(np.mean(e2a > s0))
        st_ = ~g['inclusive_pep']
        r['mult_initial_slope_strict'] = q(s0[st_]); r['D2_slope_strict'] = q(e2[st_]); r['p_D2_slope_above_mult_initial_strict'] = float(np.mean((e2 > s0)[st_]))
        def geq(cov_target):   # outlay at which the multiplier reaches a coverage level; inf if beyond its ceiling
            return np.array([np.interp(cov_target[i], covA[:, i], payA[:, i]) if cov_target[i] <= covA[-1, i] else np.inf for i in range(NDRAW)])
        Geq2 = geq(tot['D2_cov']); Geq2a = geq(tot['D2a_cov'])
        Fstar = (Geq2 - G2) / B0; Fstar_a = (Geq2a - G2a) / B0
        astar = (Geq2 - tot['D2_pay']) / np.maximum(tot['D2_claimants'], 1e-12)
        def qinf(x):
            fin = np.isfinite(x); return dict(share_never_reversed=float(np.mean(~fin)), finite=q(x[fin]) if fin.any() else None, median_all=float(np.median(x)))
        r['breakeven_fixed_cost_D2_over_B0'] = qinf(Fstar); r['breakeven_fixed_cost_D2a_over_B0'] = qinf(Fstar_a)
        r['never_reversed_D2_strict'] = float(np.mean(~np.isfinite(Fstar[~g['inclusive_pep']]))); r['never_reversed_D2_inclusive'] = float(np.mean(~np.isfinite(Fstar[g['inclusive_pep']])))
        # effective take-up threshold implied by the ceiling: D2 beats a multiplier that has reached its ceiling iff tau*(unmet need share) > generosity component
        r['unmet_share_after_status_quo'] = q(1 - tot['cov0'] / N); r['tau_threshold_ceiling'] = q((ceil - tot['cov0'] / N) / np.maximum(1 - tot['cov0'] / N, 1e-12))
        _ts = (ceil - tot['cov0'] / N) / np.maximum(1 - tot['cov0'] / N, 1e-12)
        _dl = g['delta'] if ERRORS else 0 * g['delta']
        r['tau_threshold_nominal'] = q(_ts / ((1 - _dl) * KAPPA))
        if inc in ('anthrax', 'goiania'):
            _st = ~g['inclusive_pep']
            r['tau_threshold_ceiling_strict'] = q(_ts[_st]); r['tau_threshold_nominal_strict'] = q((_ts / ((1 - _dl) * KAPPA))[_st])
        r['breakeven_fixed_cost_D2_KRWbn'] = qinf(Fstar * tot['B0'] * W_KRW / 1e9)
        r['breakeven_admin_per_claimant_D2_W'] = qinf(astar)
        r['D2b_cov'] = q(d2b_cov); r['p_D2b_beats_D1_equal_outlay'] = float(np.mean(d2b_cov > cov_eq2b))
        r['income_share_of_D2_gain'] = q((d2b_cov - d2a_cov) / np.maximum(d2_cov - cov0, 1e-9))
        r['rest_share_of_D2_gain'] = q((d2_cov - d2b_cov) / np.maximum(d2_cov - cov0, 1e-9))
        r['generosity_component'] = q(ceil - cov0); r['coverage_component'] = q(1 - ceil)
        r['p_D3_beats_by_admin_scale'] = adm_scale
        r['p_D3_beats_by_takeup'] = takeup.get(inc, {})
        r['admin_share_of_D3_outlay'] = q(tot['D3_adm'] / G3)
        r['ceiling_by_H'] = {int(h): q(ceil[g['H'] == h]) for h in H_SET}
        r['p_D3_beats_by_H'] = {int(h): float(np.mean((d3_cov > cov_eq)[g['H'] == h])) for h in H_SET}
        stH = ~g['inclusive_pep'] if inc in ('anthrax', 'goiania') else np.ones(NDRAW, bool)
        r['by_H_strict'] = {int(h): dict(ceiling=q(ceil[(g['H'] == h) & stH]), D2_cov=q(d2_cov[(g['H'] == h) & stH]),
                                          p_D2_beats=float(np.mean((d2_cov > cov_eq2)[(g['H'] == h) & stH])),
                                          p_D2a_beats=float(np.mean((d2a_cov > cov_eq2a)[(g['H'] == h) & stH])),
                                          rest_share=q(((d2_cov - d2b_cov) / np.maximum(d2_cov - cov0, 1e-9))[(g['H'] == h) & stH])) for h in H_SET}
        r['D2b_outlay_over_B0'] = q(G2b / B0)
        if inc in ('anthrax', 'goiania'):
            r['D2b_outlay_over_B0_strict'] = q((G2b / B0)[~g['inclusive_pep']])
            r['D2_outlay_over_B0_strict'] = q((G2 / B0)[~g['inclusive_pep']])
        if inc in ('anthrax', 'goiania'):
            r['ceiling_strict'] = q(ceil[~g['inclusive_pep']]); r['ceiling_inclusive'] = q(ceil[g['inclusive_pep']])
            r['p_ceiling_below_80_strict'] = float(np.mean(ceil[~g['inclusive_pep']] < 0.8))
            r['p_ceiling_below_80_inclusive'] = float(np.mean(ceil[g['inclusive_pep']] < 0.8))
            for lab_, msk in (('strict', ~g['inclusive_pep']), ('inclusive', g['inclusive_pep'])):
                r[f'coverage_status_quo_{lab_}'] = q(cov0[msk]); r[f'D3_cov_{lab_}'] = q(d3_cov[msk]); r[f'D1_cov_at_D3_outlay_{lab_}'] = q(cov_eq[msk])
            r['p_D3_beats_strict'] = float(np.mean((d3_cov > cov_eq)[~g['inclusive_pep']]))
            r['p_D3_beats_inclusive'] = float(np.mean((d3_cov > cov_eq)[g['inclusive_pep']]))
            for lab_, msk in (('strict', ~g['inclusive_pep']), ('inclusive', g['inclusive_pep'])):
                r[f'D2_cov_{lab_}'] = q(d2_cov[msk]); r[f'D4_cov_{lab_}'] = q(d4_cov[msk])
                r[f'D2a_cov_{lab_}'] = q(d2a_cov[msk]); r[f'p_D2a_beats_{lab_}'] = float(np.mean((d2a_cov > cov_eq2a)[msk]))
                r[f'gate_share_of_D2_gain_{lab_}'] = q(((d2a_cov - cov0) / np.maximum(d2_cov - cov0, 1e-9))[msk])
                r[f'income_share_of_D2_gain_{lab_}'] = q(((d2b_cov - d2a_cov) / np.maximum(d2_cov - cov0, 1e-9))[msk])
                r[f'rest_share_of_D2_gain_{lab_}'] = q(((d2_cov - d2b_cov) / np.maximum(d2_cov - cov0, 1e-9))[msk])
                r[f'D2b_cov_{lab_}'] = q(d2b_cov[msk]); r[f'p_D2b_beats_{lab_}'] = float(np.mean((d2b_cov > cov_eq2b)[msk]))
                r[f'D1_cov_at_D2_outlay_{lab_}'] = q(cov_eq2[msk])
                r[f'p_D2_beats_{lab_}'] = float(np.mean((d2_cov > cov_eq2)[msk])); r[f'p_D4_beats_{lab_}'] = float(np.mean((d4_cov > cov_eq4)[msk]))
                r[f'generosity_component_{lab_}'] = q((ceil - cov0)[msk]); r[f'coverage_component_{lab_}'] = q((1 - ceil)[msk])
                r[f'p_ceiling_below_boston_{lab_}'] = None
            r['_ceil_strict_arr'] = None
        r.pop('_ceil_strict_arr', None)
        facts[inc] = r; base[inc] = ceil; incl_mask = g['inclusive_pep']
        curves[inc] = dict(alphas=alphas.tolist(), cov_p05=np.percentile(covA_r, 5, 1).tolist(),
                           cov_med=np.median(covA_r, 1).tolist(), cov_p95=np.percentile(covA_r, 95, 1).tolist(),
                           ceil_med=float(np.median(ceil)),
                           pay_med=np.median(payA / np.maximum(tot['B0'], 1e-9), 1).tolist(),
                           d3_cov_med=float(np.median(d3_cov)), d3_pay_med=float(np.median(G3 / np.maximum(tot['B0'], 1e-9))),
                           d2_cov_med=float(np.median(d2_cov)),
                           d2_pay_med=float(np.median((tot['D2_pay'] + tot['D2_adm']) / np.maximum(tot['B0'], 1e-9))))
    rng_state = None
    d_t = df[df.incident == 'tokyo']; tt, cA, pA, _ = simulate(d_t, g, alphas, p5_prior=(0.6, 1.0))
    ce_t = tt['N_reached'] / tt['N']
    facts['tokyo']['ceiling_p5_06_1'] = q(ce_t); facts['tokyo']['p_ceiling_below_80_p5_06_1'] = float(np.mean(ce_t < 0.8))
    facts['tokyo']['p_below_boston_p5_06_1'] = float(np.mean(ce_t < base['boston']))
    # CBRN vs conventional comparator: share of draws in which each CBRN ceiling is below Boston's
    facts['p_ceiling_below_boston'] = {k: float(np.mean(base[k] < base['boston'])) for k in base if k != 'boston'}
    for k in ('anthrax', 'goiania'):
        facts[k]['p_ceiling_below_boston_strict'] = float(np.mean((base[k] < base['boston'])[~incl_mask]))
        facts[k]['p_ceiling_below_boston_inclusive'] = float(np.mean((base[k] < base['boston'])[incl_mask]))
    # count-based exclusion bounds (no cost assumptions): p5 in {0,1}; PEP strict/inclusive
    bounds = {}
    for inc, d in df.groupby('incident', sort=False):
        tot_n = d.n.sum()
        def unr(p5, incl, pm):
            u = 0
            for _, rw in d.iterrows():
                u += rw.n * (1 - float(reach_share(rw.stratum, np.array([p5]), np.array([incl]), np.array([pm]))[0]))
            return u / tot_n
        ub = unr(0, False, 0.0); ub_incl = unr(0, True, 0.0); lb_strict = unr(1, False, PM[1]); lb_incl = unr(1, True, PM[1])
        lb_strict_nopm = unr(1, False, 0.0)
        bounds[inc] = dict(persons=int(tot_n), unreached_ub=ub, unreached_lb_strict=lb_strict, unreached_lb=lb_incl)
        facts[inc].update(unreached_ub_incl=ub_incl, unreached_ub=ub, unreached_lb_strict=lb_strict, unreached_lb=lb_incl, unreached_lb_strict_nopm=lb_strict_nopm)
    (ROOT / 'facts').mkdir(exist_ok=True)
    json.dump(facts, open(ROOT / 'facts/facts_model.json', 'w'), indent=1)
    json.dump(curves, open(ROOT / 'facts/curves.json', 'w'))
    print('p_ceiling_below_boston', facts['p_ceiling_below_boston'])
    for k in df.incident.unique(): print(k, 'adm', facts[k]['p_D3_beats_by_admin_scale'], 'admshare', facts[k]['admin_share_of_D3_outlay'], 'beyond_need@a1', facts[k]['beyond_need_share_at_alpha1'])
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in
          ('persons','unreached_lb','unreached_lb_strict','unreached_ub','coverage_status_quo','ceiling','p_ceiling_below_80',
           'alpha80_finite_share','alpha60_finite_share','alpha60_median_if_finite','D3_cov','D1_cov_at_D3_outlay',
           'p_D3_beats_D1_equal_outlay','D3_outlay_over_B0','ceiling_strict','ceiling_inclusive','D2_cov','ceiling_by_H','p_D3_beats_by_H')})
           for k, v in facts.items()}, indent=1))

if __name__ == '__main__':
    main()
