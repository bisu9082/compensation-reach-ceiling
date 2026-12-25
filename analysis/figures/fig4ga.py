
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_os.path.dirname(_D))
import sys, json, numpy as np; sys.path.insert(0,_os.path.join(_R,'analysis','figures'))
from style import *
import importlib.util as iu
spec = iu.spec_from_file_location('p',_os.path.join(_os.path.join(_R,'analysis'),'14_plume.py')); P = iu.module_from_spec(spec); spec.loader.exec_module(P)
D = json.load(open(_os.path.join(_R,'facts','facts_crc_rho.json')))
RHO = np.array(D['rho']); C = D['curves']; OBS = D['observed']
XS, RD = 200.0, 30.0
CK = [('crc_jp','Japan 2008','#1b7837','-'), ('crc_kr','Korea','#2166ac','--'),
      ('crc_ukt','UK 2012 tariff','#b2182b','-.'), ('crc_ukh','UK 2012 special expenses','#762a83',(0,(1,1)))]
NMO = {'tokyo':'Tokyo','anthrax':'anthrax','goiania':'Goi\u00e2nia','polonium':'Po-210',
       'salisbury':'Salisbury','boston':'Boston'}

def contour(key, Cn):
    sy, sz = P.SIG[key]; x = P.XG; Sy = sy(x); Sz = sz(x); g = 1/(Sy*Sz); m = g > Cn
    return x[m], Sy[m]*np.sqrt(2*np.maximum(np.log(g[m]/Cn), 0))

# ================= Fig 4 =================
fig = plt.figure(figsize=(W, 6.9))
gs = fig.add_gridspec(2, 2, height_ratios=[0.74, 1.0], hspace=0.38, wspace=0.30,
                      left=0.105, right=0.975, top=0.945, bottom=0.085)

ax = fig.add_subplot(gs[0,0]); despine(ax); panel(ax, 'a', dx=-0.20)
for key,col,nm in ((('open','F'),'#b2182b','stable, open country (F)'),
                   (('urban','AB'),'#1b7837','unstable, urban (A\u2013B)')):
    sy, sz = P.SIG[key]; Cs = 1/(sy(XS)*sz(XS)); Y0 = sy(XS)
    xm, ym = contour(key, Cs/RD); xq, yq = contour(key, Cs); r = P.rho(key, RD, XS)
    ax.fill_between(xm/XS, ym/Y0, -ym/Y0, color=col, alpha=0.15, lw=0, label=f'{nm}: $\\rho$ = {r:.0f}')
    ax.plot(xm/XS, ym/Y0, color=col, lw=1.0); ax.plot(xm/XS, -ym/Y0, color=col, lw=1.0)
    ax.fill_between(xq/XS, yq/Y0, -yq/Y0, color=col, alpha=0.38, lw=0)
    ax.plot(xq/XS, yq/Y0, color=col, lw=1.3); ax.plot(xq/XS, -yq/Y0, color=col, lw=1.3)
ax.set_xscale('log'); ax.set_xlim(0.02, 60)
ax.set_xlabel('downwind distance / $x_s$'); ax.set_ylabel('crosswind / $\\sigma_y(x_s)$')
ax.grid(ls=':', lw=0.5, color='0.82')
ax.legend(loc='upper left', frameon=True, framealpha=0.94, fontsize=8,
          handlelength=1.2, handletextpad=0.5, borderpad=0.4)

ax = fig.add_subplot(gs[0,1]); despine(ax); panel(ax, 'b', dx=-0.20)
Rs = np.logspace(0.3, 3, 60)
for key,col,nm in ((('open','A'),'#2166ac','open A'), (('open','D'),'#4393c3','open D'),
                   (('open','F'),'#b2182b','open F'), (('urban','AB'),'#1b7837','urban A\u2013B'),
                   (('urban','D'),'#7fbc41','urban D'), (('urban','EF'),'#762a83','urban E\u2013F')):
    ax.plot(Rs, [P.rho(key,R,XS)/(R-1) for R in Rs], color=col, lw=1.3, label=nm)
ax.axhline(1.0, ls='--', color='0.4', lw=1.0)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('threshold ratio  $R$'); ax.set_ylabel(r'amplification  $\rho/(R-1)$')
ax.grid(ls=':', lw=0.5, color='0.82')
ax.legend(loc='upper left', frameon=True, framealpha=0.94, fontsize=8, ncol=2,
          handlelength=1.2, handletextpad=0.5, columnspacing=0.9, borderpad=0.4)

ax = fig.add_subplot(gs[1,:]); despine(ax); panel(ax, 'c', dx=-0.095)
x = np.maximum(RHO, 0.25)
for k,nm,col,ls in CK:
    ax.fill_between(x, C[k]['lo'], C[k]['hi'], color=col, alpha=0.12, lw=0)
    ax.plot(x, C[k]['md'], color=col, ls=ls, lw=1.7, label=nm)
ax.set_xscale('log'); ax.set_xlim(0.25, 3000); ax.set_ylim(0, 1.06)
for rv in (75, 216): ax.axvline(rv, color='0.5', ls='--', lw=0.8)
ys = {'boston':0.60,'tokyo':0.54,'salisbury':0.48,'goiania':0.42,'anthrax':0.60,'polonium':0.54}
for k,v in OBS.items():
    ax.plot([v,v],[0,1.02], color='0.75', lw=0.6, zorder=1)
    ax.text(v, ys[k], NMO[k], fontsize=8, rotation=90, va='bottom', ha='center', color='0.25')
ax.set_xlabel(r'exposure ratio  $\rho$ = persons with medical contact who fail the qualifying condition, per person who passes')
ax.set_ylabel('Compensation Reach Ceiling  $\\bar{q}$')
ax.grid(ls=':', lw=0.5, color='0.82')
ax.legend(loc='upper right', frameon=True, framealpha=0.96, fontsize=8, borderpad=0.5, handlelength=1.4)
save(fig, _os.path.join(_R,'figs','Fig4')); plt.close(fig)

# ================= Graphical abstract =================
fig = plt.figure(figsize=(W, 3.5))
gs = fig.add_gridspec(1, 2, width_ratios=[0.78, 1.0], wspace=0.36,
                      left=0.165, right=0.975, top=0.875, bottom=0.175)
ax = fig.add_subplot(gs[0]); despine(ax)
pts = {'Japan 2008':(1, 0.25,'#1b7837','o'), 'Korea':(35, 0.72,'#2166ac','s'),
       'UK 2012':(91, 0.92,'#b2182b','^')}
for nm,(xx,yy,col,mk) in pts.items():
    ax.plot(xx, yy, mk, ms=8, color=col, zorder=4)
    ax.annotate(nm, (xx,yy), xytext=(0,11), textcoords='offset points', ha='center',
                fontsize=8, color=col, fontweight='bold')
ax.set_xscale('log'); ax.set_xlim(0.5, 400); ax.set_ylim(0, 1.18)
ax.set_xticks([1,7,35,91]); ax.set_xticklabels(['1 d','1 wk','5 wk','13 wk'])
ax.set_yticks([0.25,0.72,0.92]); ax.set_yticklabels(['bodily\nharm only','+ mental\ntreatment','+ disabling\nmental injury'])
ax.set_xlabel('duration threshold')
ax.set_ylabel('kinds of harm admitted')
ax.grid(ls=':', lw=0.5, color='0.82')
ax.text(0.5, 1.035, 'A gate has two dimensions', transform=ax.transAxes, ha='center',
        va='bottom', fontsize=8.5, fontweight='bold')

ax = fig.add_subplot(gs[1]); despine(ax)
for k,nm,col,ls in CK[:3]:
    ax.plot(x, C[k]['md'], color=col, ls=ls, lw=2.0, label=nm)
ax.set_xscale('log'); ax.set_xlim(0.25, 3000); ax.set_ylim(0, 1.06)
ax.axvline(75, color='0.5', ls='--', lw=0.9)
ax.annotate('the ranking inverts\nat $\\rho \\approx 75$', xy=(75,0.185), xytext=(5.0,0.63),
            fontsize=8, color='0.2', ha='center', va='bottom',
            bbox=dict(fc='white', ec='0.7', lw=0.5, alpha=0.95, pad=2.5),
            arrowprops=dict(arrowstyle='-|>', color='0.45', lw=0.9, shrinkA=2, shrinkB=2))
ax.text(0.30, 0.035, 'conventional-like', fontsize=8, color='0.4', ha='left')
ax.text(2400, 0.30, 'exposure-dominated', fontsize=8, color='0.4', ha='right')
ax.set_xlabel(r'exposure ratio  $\rho$')
ax.set_ylabel('Compensation Reach Ceiling')
ax.grid(ls=':', lw=0.5, color='0.82')
ax.legend(loc='upper right', frameon=False, fontsize=8, handlelength=1.4)
ax.text(0.5, 1.035, 'so a longer threshold is not always a lower ceiling', transform=ax.transAxes,
        ha='center', va='bottom', fontsize=8.5, fontweight='bold')
save(fig, _os.path.join(_R,'figs','GraphicalAbstract')); plt.close(fig)
print('fig4 + GA done')
