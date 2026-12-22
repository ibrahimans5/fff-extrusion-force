"""
Summary figure for the README: predicted vs measured force for every held-out point,
for Bellini alone, the random forest without physics, and the hybrid.
Reads results/full_tuned, writes figures/summary.png.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from score import load_all

HERE = os.path.dirname(os.path.abspath(__file__))
P = load_all(os.path.join(HERE, 'results', 'full_tuned'))

PANELS = [('bare_physics', 'Bellini alone'), ('random_forest', 'Random forest (no physics)'),
          ('hybrid_rf', 'Hybrid: Bellini + random forest')]
SOURCES = [('Wolff_2024', 'Wolff 2024', '#4477AA', 'o'),
           ('Serdeczny_2020', 'Serdeczny 2020', '#EE6677', 's'),
           ('Quintana_2021', 'Colón Quintana 2021', '#228833', '^')]


def msa(r):
    return 100 * (np.exp(np.median(np.abs(np.log(r)))) - 1)


def weighted_msa(d):
    """Error per held-out material, weighted by its number of points (as in the results table)."""
    g = d.groupby('material')
    return np.average(g.apply(lambda x: msa(x.pred / x.force_N)), weights=g.size())


plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharex=True, sharey=True)
lo, hi = 0.05, 150
line = np.array([lo, hi])
for ax, (app, title) in zip(axes, PANELS):
    d = P[P.approach == app]
    ax.fill_between(line, line / 1.2, line * 1.2, color='0.85', lw=0, label='±20 %')
    ax.plot(line, line, color='0.3', lw=0.8)
    for src, lab, c, m in SOURCES:
        s = d[d.source == src]
        ax.scatter(s.force_N, s.pred, s=9, c=c, marker=m, alpha=0.6, lw=0, label=lab)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_title(f'{title}\nerror {weighted_msa(d):.0f} %', fontsize=10)
    ax.set_xlabel('Measured force (N)')
axes[0].set_ylabel('Predicted force (N)')
axes[0].legend(loc='upper left', fontsize=8, frameon=False, markerscale=1.5)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'figures', 'summary.png'), dpi=150, bbox_inches='tight', pad_inches=0.15)
print('saved figures/summary.png')
