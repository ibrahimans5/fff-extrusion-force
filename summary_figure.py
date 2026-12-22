"""
Figures for the README, from results/full_tuned:
    figures/summary.png        predicted vs measured force for every held-out point
                               (Bellini alone, random forest without physics, hybrid)
    figures/example_curve.png  force vs feed rate for one measured curve
                               (ABS Novodur H605, E3D Volcano 0.4 mm nozzle, 240 C)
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
plt.close(fig)
print('saved figures/summary.png')

# ---------------------------------------------------------------- example curve
MAT, NOZZLE, T = 'ABS_NovodurH605', 'W_N3', 240
CURVES = [('bare_physics', 'Bellini alone', '0.45', '--'),
          ('random_forest', 'Random forest (no physics)', '#228833', '-.'),
          ('hybrid_rf', 'Hybrid: Bellini + random forest', '#EE6677', '-')]
c = P[(P.material == MAT) & (P.nozzle_key == NOZZLE) & (P.temp_C == T)]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
m = c[c.approach == 'hybrid_rf'].sort_values('filament_velocity_mm_s')
ax.plot(m.filament_velocity_mm_s, m.force_N, color='k', lw=1, zorder=3)
lin = m[m.linear]; nl = m[~m.linear]
ax.scatter(lin.filament_velocity_mm_s, lin.force_N, s=28, c='k', zorder=4, label='Measured, linear regime')
ax.scatter(nl.filament_velocity_mm_s, nl.force_N, s=28, facecolors='white', edgecolors='k', zorder=4,
           label='Measured, nonlinear regime')
for app, lab, col, ls in CURVES:
    d = c[c.approach == app].sort_values('filament_velocity_mm_s')
    ax.plot(d.filament_velocity_mm_s, d.pred, color=col, ls=ls, lw=2,
            label=f'{lab} [{msa(d.pred / d.force_N):.0f} %]')
ax.set_xlabel('Feed rate (mm/s)'); ax.set_ylabel('Force (N)'); ax.set_ylim(bottom=0)
ax.legend(fontsize=8.5, frameon=False, loc='upper left')
ax.set_title('ABS Novodur H605, E3D Volcano 0.4 mm nozzle, 240 °C — material not seen in training', fontsize=10)
fig.savefig(os.path.join(HERE, 'figures', 'example_curve.png'), dpi=150, bbox_inches='tight', pad_inches=0.15)
print('saved figures/example_curve.png')
