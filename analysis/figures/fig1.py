
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_os.path.dirname(_D))
import sys, json, numpy as np; sys.path.insert(0,_os.path.join(_R,'analysis','figures'))
from style import *
from matplotlib.lines import Line2D

F = json.load(open(_os.path.join(_R,'facts','facts_three_rulesets.json')))
INC = ['tokyo','anthrax','goiania','polonium','salisbury','boston']
NM = {'tokyo':'Tokyo sarin 1995','anthrax':'US anthrax letters 2001','goiania':'Goi\u00e2nia Cs-137 1987',
      'polonium':'London Po-210 2006','salisbury':'Salisbury Novichok 2018','boston':'Boston Marathon 2013'}
KEYS = [('crc_jp_strict','Japan 2008','#1b7837'), ('crc_kr_strict','Korea','#2166ac'),
        ('crc_uk_tariff','UK 2012 tariff','#b2182b'), ('crc_uk_health','UK 2012 special expenses','#762a83')]
QUAL = ('death','disab_care','disab_other','injury_long')

fig = plt.figure(figsize=(W, 6.9))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.80], hspace=0.40, wspace=0.07,
                      left=0.225, right=0.985, top=0.905, bottom=0.165)

ax = fig.add_subplot(gs[0, :]); despine(ax); panel(ax, 'a', dx=-0.245, dy=1.115)
h = 0.19
for j,(k,lab,col) in enumerate(KEYS):
    ys = np.arange(len(INC)) + (j-1.5)*h
    lo = np.array([F[i][k][0] for i in INC]); md = np.array([F[i][k][1] for i in INC])
    hi = np.array([F[i][k][2] for i in INC])
    ax.barh(ys, hi-lo, left=lo, height=h*0.80, color=col, alpha=0.25, lw=0)
    ax.plot(md, ys, 'o', color=col, ms=3.4, zorder=3)
    for y,v,e in zip(ys, md, hi): ax.text(e+0.012, y, f'{v:.2f}', ha='left', va='center', fontsize=8, color=col)
ax.set_yticks(range(len(INC))); ax.set_yticklabels([NM[i] for i in INC])
ax.invert_yaxis(); ax.set_xlim(0, 1.10); ax.set_xticks(np.arange(0,1.01,0.2))
ax.set_xlabel('Compensation Reach Ceiling  $\\bar{q}$')
ax.grid(axis='x', ls=':', lw=0.5, color='0.78')
ax.legend(handles=[Line2D([],[],marker='o',ls='none',color=c,ms=3.4,label=l) for _,l,c in KEYS],
          loc='lower center', bbox_to_anchor=(0.5, 1.005), ncol=4, frameon=False,
          handletextpad=0.35, columnspacing=1.5, fontsize=8)

COLS = ['#4d4d4d', '#f4a582', '#92c5de']
for n,(key,rn,ltr) in enumerate((('kr','Korea','b'), ('ukt','UK 2012 tariff','c'))):
    ax = fig.add_subplot(gs[1, n]); despine(ax); panel(ax, ltr, dx=(-0.30 if n==0 else -0.06), dy=1.06)
    for i,inc in enumerate(INC):
        by = F[inc]['by_stratum']
        reach = sum(by[s][key] for s in by)
        unq = sum(by[s]['N']-by[s][key] for s in by if s in QUAL)
        unc = sum(by[s]['N']-by[s][key] for s in by if s not in QUAL)
        tot = reach+unq+unc; left = 0.0
        for v,c in ((reach/tot,COLS[0]),(unq/tot,COLS[1]),(unc/tot,COLS[2])):
            ax.barh(i, v, left=left, height=0.62, color=c, lw=0.4, edgecolor='white'); left += v
    ax.set_yticks(range(len(INC)))
    if n == 0: ax.set_yticklabels([NM[i].rsplit(' ',1)[0] for i in INC])
    else: ax.set_yticklabels([])
    ax.invert_yaxis(); ax.set_xlim(0,1); ax.set_xticks([0,0.5,1.0])
    ax.set_xlabel('share of total need')
    ax.text(0.5, 1.03, rn, transform=ax.transAxes, ha='center', va='bottom', fontsize=8)
    ax.grid(axis='x', ls=':', lw=0.5, color='0.78'); ax.tick_params(axis='y', length=0)
    if n == 0:
        ax.legend(handles=[plt.Rectangle((0,0),1,1,fc=c,ec='white',lw=0.4) for c in COLS],
                  labels=['reached by the scheme',
                          'unreached, held by persons with a qualifying-type injury',
                          'unreached, held by persons with medical contact only'],
                  loc='upper left', bbox_to_anchor=(0.0,-0.30), ncol=1, frameon=False,
                  fontsize=8, handlelength=1.3, handletextpad=0.5)
save(fig, _os.path.join(_R,'figs','Fig1'))
