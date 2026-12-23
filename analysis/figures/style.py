
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_os.path.dirname(_D))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
W = 6.85          # 174 mm, Springer single-column-text width
plt.rcParams.update({
 'font.family':'Liberation Sans', 'font.size':8,
 'axes.labelsize':8.5, 'axes.titlesize':8.5,
 'xtick.labelsize':8, 'ytick.labelsize':8, 'legend.fontsize':8,
 'axes.linewidth':0.6, 'xtick.major.width':0.6, 'ytick.major.width':0.6,
 'xtick.major.size':2.6, 'ytick.major.size':2.6,
 'lines.linewidth':1.2, 'patch.linewidth':0.5,
 'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
 'figure.dpi':100, 'savefig.dpi':600, 'savefig.facecolor':'white',
})
def panel(ax, letter, dx=-0.085, dy=1.045):
    ax.text(dx, dy, f'({letter})', transform=ax.transAxes, fontsize=9,
            fontweight='bold', va='bottom', ha='left')
def despine(ax):
    for s in ('top','right'): ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
def save(fig, name):
    fig.savefig(f'{name}.pdf'); fig.savefig(f'{name}.png', dpi=600)
    import PIL.Image as I; im = I.open(f'{name}.png')
    print(f'{name}: {im.size[0]}x{im.size[1]} px, {fig.get_size_inches()[0]*25.4:.0f}x{fig.get_size_inches()[1]*25.4:.0f} mm')
