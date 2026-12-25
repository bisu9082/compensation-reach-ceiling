
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_os.path.dirname(_D))
import sys, json, numpy as np; sys.path.insert(0,_os.path.join(_R,'analysis','figures'))
from style import *
from matplotlib.colors import LinearSegmentedColormap
import importlib.util as iu

F3 = json.load(open(_os.path.join(_R,'facts','facts_three_rulesets.json')))
SB = json.load(open(_os.path.join(_R,'facts','facts_sobol.json')))
PR = json.load(open(_os.path.join(_R,'facts','facts_crc_rho.json')))
INC = ['tokyo','anthrax','goiania','polonium','salisbury','boston']
SH = {'tokyo':'Tokyo','anthrax':'anthrax','goiania':'Goi\u00e2nia','polonium':'Po-210',
      'salisbury':'Salisbury','boston':'Boston'}

# ================= Fig 2 =================
fig = plt.figure(figsize=(W, 6.4))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.92], hspace=0.62,
                      left=0.115, right=0.975, top=0.955, bottom=0.085)
ax = fig.add_subplot(gs[0]); despine(ax); panel(ax, 'a', dx=-0.125)
THR = [1, 35, 91, 196]
KQ = ['crc_jp_strict','crc_kr_strict','crc_uk_tariff','crc_uk_health']
for i in INC:
    v = [F3[i][k][1] for k in KQ]; up = v[1] > v[0]
    _c = '#d95f02' if up else '0.45'; _lw = 1.6 if up else 1.0; _z = 3 if up else 2
    # solid across the three rule-set gates; dashed into the component ceiling, which is not a gate
    ax.plot(THR[:3], v[:3], '-o', ms=2.8, lw=_lw, color=_c, zorder=_z)
    ax.plot(THR[2:], v[2:], '--o', ms=2.8, lw=_lw, color=_c, zorder=_z)
    ax.annotate(SH[i], (196, v[3]), xytext=(9, {'boston':9,'tokyo':-2,'salisbury':10,
                'goiania':4,'anthrax':4,'polonium':-9}[i]), textcoords='offset points',
                fontsize=8, va='center', color='#d95f02' if up else '0.3',
                arrowprops=dict(arrowstyle='-', color='#d95f02' if up else '0.6', lw=0.5, shrinkA=1, shrinkB=1))
ax.set_xscale('log'); ax.set_xticks(THR)
ax.set_xticklabels(['1 d\nJapan','35 d\nKorea','91 d\nUK tariff','196 d\nUK para 50'])
ax.set_xlim(0.8, 900); ax.set_ylim(-0.08, 1.08)
ax.set_xlabel('duration threshold in days (last point: special-expenses test, not a gate)')
ax.set_ylabel('Compensation Reach Ceiling  $\\bar{q}$')
ax.grid(ls=':', lw=0.5, color='0.8')
ax.plot([], [], '-o', ms=2.8, color='#d95f02', lw=1.6, label='ceiling rises from Japan to Korea')
ax.plot([], [], '-o', ms=2.8, color='0.45', lw=1.0, label='ceiling falls')
ax.legend(loc='upper center', bbox_to_anchor=(0.5,-0.26), ncol=2, frameon=False,
          fontsize=8, handletextpad=0.5, columnspacing=1.6)

ax = fig.add_subplot(gs[1]); despine(ax); panel(ax, 'b', dx=-0.125)
cats = ['Death\n\u00a520m','Disability\ncare \u00a530m','Disability\nsevere \u00a520m',
        'Disability\nother \u00a55m','Serious injury\n\u00a51m','Other injury\n\u00a5100k']
app=[25,6,5,125,1258,4665]; rul=[25,6,1,125,1211,4702]; pay=[25,6,1,124,1208,4699]
x=np.arange(6); w=0.27
for d,c,l in ((app,'#9ecae1','applications'),(rul,'#4292c6','rulings'),(pay,'#08519c','payments')):
    ax.bar(x+(( -1 if l=='applications' else 0 if l=='rulings' else 1)*w), d, w,
           color=c, edgecolor='0.35', lw=0.4, label=l)
ax.set_yscale('log'); ax.set_ylim(0.6, 60000)
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8)
ax.set_ylabel('claims (log scale)')
ax.grid(axis='y', ls=':', lw=0.5, color='0.8')
ax.legend(loc='upper left', frameon=False, fontsize=8, ncol=3, handletextpad=0.4, columnspacing=1.0)
ax.annotate('1 of 5 granted', xy=(2.0, 1.15), xytext=(2.0, 9), ha='center', va='bottom',
            fontsize=8, color='#b2182b',
            arrowprops=dict(arrowstyle='-|>', color='#b2182b', lw=0.9, shrinkA=2, shrinkB=2))
ax.annotate('47 leave the serious-injury category,\n37 arrive in the lower one',
            xy=(4.72, 5400), xytext=(1.62, 2600), fontsize=8, color='#b2182b', ha='center', va='center',
            bbox=dict(fc='white', ec='#b2182b', lw=0.5, alpha=0.96, pad=2.5),
            arrowprops=dict(arrowstyle='-|>', color='#b2182b', lw=0.9,
                            connectionstyle='arc3,rad=-0.18', shrinkA=3, shrinkB=3))
save(fig, _os.path.join(_R,'figs','Fig2')); plt.close(fig)

# ================= Fig 3 =================
PRE = {'p5':'$p_5$ five-week gate','pm':'$p_m$ mental route','incl_u':'legal reading',
       'H_u':'$H$ horizon','theta13':r'$\theta_{13}$ UK 13-week','lam':r'$\lambda$ UK mental'}
def lab(p):
    if p in PRE: return PRE[p]
    s,k = p.split('.')
    s = {'injury_long':'longer treatment','injury_short':'short injury','exposed_monitored':'monitored only',
         'exposed_pep':'prophylaxis only','disab_other':'other disability','death':'death'}.get(s,s)
    return f'{s} \u00b7 {k}'
def cols_for(out, gate):
    keep=[g for g in gate if max((t['ST'] for i in INC for t in SB[i][out]['full'] if t['input']==g), default=0)>=0.02]
    cost=sorted({t['input'] for i in INC for t in SB[i][out]['full'] if t['ST']>=0.08} - set(PRE))
    return keep+cost
CM = LinearSegmentedColormap.from_list('st',['#ffffff','#c6dbef','#6baed6','#2171b5','#08306b'])
fig = plt.figure(figsize=(W, 7.0))
gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.08], hspace=1.05,
                      left=0.115, right=0.90, top=0.965, bottom=0.085)
for n,(out,gate,ltr) in enumerate((('crc_kr',['p5','pm','incl_u'],'a'),
                                   ('crc_ukt',['p5','pm','theta13','lam'],'b'))):
    cols = cols_for(out, gate)
    M = np.zeros((len(INC), len(cols)))
    for r,i in enumerate(INC):
        d={t['input']:t['ST'] for t in SB[i][out]['full']}
        for c,p in enumerate(cols): M[r,c]=max(d.get(p,0.0),0.0)
    ax = fig.add_subplot(gs[n]); panel(ax, ltr, dx=-0.125, dy=1.07)
    im = ax.imshow(M, cmap=CM, vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([lab(c) for c in cols], fontsize=8, rotation=34, ha='right', rotation_mode='anchor')
    ax.set_yticks(range(len(INC))); ax.set_yticklabels([SH[i] for i in INC])
    for r in range(len(INC)):
        for c in range(len(cols)):
            if M[r,c] >= 0.005:
                ax.text(c, r, f'{M[r,c]:.2f}', ha='center', va='center', fontsize=8,
                        color='white' if M[r,c]>0.55 else '0.15')
    ax.set_xticks(np.arange(-.5,len(cols),1), minor=True); ax.set_yticks(np.arange(-.5,len(INC),1), minor=True)
    ax.grid(which='minor', color='white', lw=1.0); ax.tick_params(which='minor', length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.015)
    cb.ax.tick_params(labelsize=8); cb.set_label('$S_T$', fontsize=8)
ax = fig.add_subplot(gs[2]); despine(ax); panel(ax, 'c', dx=-0.125)
DG = [('London Po-210', '#2166ac', 'o',
       [(0.0,0.995,0.107,'treatment',(7,-13)), (17/753,0.943,0.129,'6 mSv',(7,9)),
        (53/753,0.716,0.177,'1 mSv',(7,9)), (139/753,0.272,0.281,'reporting level',(7,6))]),
      ('Goi\u00e2nia Cs-137', '#b2182b', 's',
       [(0.0,0.415,0.337,'treatment',(7,-11)), (30/229,0.054,0.872,'confirmed internal uptake',(-6,13))])]
for nm, col, mk, pts in DG:
    xs = [p[0]*100 for p in pts]; ys = [p[1] for p in pts]
    ax.plot(xs, ys, mk+'-', color=col, ms=5, lw=1.3, label=nm)
    for (xx, yy, crc, lb, off) in pts:
        ha = 'right' if off[0] < 0 else 'left'
        ax.annotate(f'{lb}\n$\\bar{{q}}$ = {crc:.2f}', (xx*100, yy), xytext=off,
                    textcoords='offset points', fontsize=8, color=col, va='center', ha=ha)
ax.set_xlim(-2.5, 29); ax.set_ylim(-0.06, 1.12)
ax.set_xlabel('share of the monitored or contaminated group the gate admits on measurement (%)')
ax.set_ylabel('$S_T$ of the mental-\nhealth route $p_m$')
ax.grid(ls=':', lw=0.5, color='0.8')
ax.legend(loc='upper right', frameon=False, fontsize=8, handletextpad=0.5)
save(fig, _os.path.join(_R,'figs','Fig3')); plt.close(fig)
print('fig2, fig3 done')
