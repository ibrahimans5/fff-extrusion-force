"""
plots.py -- comparison figures for one LOMO results folder (run score.py first).
USAGE:  python plots.py [results/full]
OUTPUT (figures/gallery_<folder>/):
  parity_overview.png   predicted vs measured, all rows: Bellini, RF, hybrid RF, hybrid GP
  fig5style_*.png       one per material x nozzle at its most-measured temperature: measured vs all six approaches
  fig1style_*.png       one per material x nozzle, all temperatures: measured vs Bellini
  gallery_<folder>.pdf  all of the above;  _index.txt  list of files
Measured points: filled = linear regime, hollow = nonlinear. Every prediction is held-out (LOMO).
"""
import pandas as pd, numpy as np, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

RD = sys.argv[1] if len(sys.argv) > 1 else 'results/full'
OUT = 'figures/gallery_' + os.path.basename(RD.rstrip('/'))
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'figure.max_open_warning': 0, 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.6})

MATS = ['PP_DR7037_01', 'ABS_NovodurP2HAT', 'ABS_NovodurH605', 'PP_CP393',
        'ABS_CycolacMG94', 'PLA_MatterHackers', 'PLA_3DEPremium', 'ABS_COEX']
APPS = ['bare_physics', 'svr', 'blackbox_gpr', 'random_forest', 'hybrid_rf', 'hybrid_gp']
LABELS = {
    'measured': 'Measured (experimental data)',
    'bare_physics': 'Physics-only model (Bellini, no ML)',
    'svr': 'Support Vector Regression (no physics)',
    'blackbox_gpr': 'Gaussian Process Regression (no physics)',
    'random_forest': 'Random Forest (no physics)',
    'hybrid_rf': 'Physics-Informed Random Forest (hybrid)',
    'hybrid_gp': 'Physics-Informed Gaussian Process (hybrid)'}
COLOURS = {'measured': '#000000', 'bare_physics': '#8C8C8C', 'svr': '#C44E52',
           'blackbox_gpr': '#4C72B0', 'random_forest': '#55A868',
           'hybrid_rf': '#DD8452', 'hybrid_gp': '#8172B2'}
STYLES = {'bare_physics': dict(linestyle='--', linewidth=1.8, zorder=2),
          'svr': dict(linestyle='-', linewidth=2.0, zorder=3),
          'blackbox_gpr': dict(linestyle='-', linewidth=2.0, zorder=3),
          'random_forest': dict(linestyle='-.', linewidth=2.2, zorder=3),
          'hybrid_rf': dict(linestyle=':', linewidth=2.6, zorder=4),
          'hybrid_gp': dict(linestyle=':', linewidth=2.6, zorder=4)}
HOTEND = {'V6': 'E3D V6', 'Volcano': 'E3D Volcano'}
TCMAP = LinearSegmentedColormap.from_list('t', ['#2c7bb6', '#abd9e9', '#fdae61', '#d7191c'])

def load(app, mat):
    p = f'{RD}/{app}__{mat}__predictions.csv'
    return pd.read_csv(p) if os.path.exists(p) else None

def nozzle_label(g):
    r = g.iloc[0]
    return f"{HOTEND.get(str(r.hotend), r.hotend)}, {r.nozzle_mm:g} mm ({r.nozzle_key})"

def mape(y, p): return np.median(np.abs(p - y) / y) * 100

def measured(ax, g, size=7):
    lin, nl = g[g.linear], g[~g.linear]
    ax.plot(g.filament_velocity_mm_s, g.force_N, '-', color='k', lw=1.2, zorder=5)
    ax.plot(lin.filament_velocity_mm_s, lin.force_N, 'o', color='k', ms=size, zorder=6,
            label='Measured, linear regime')
    if len(nl):
        ax.plot(nl.filament_velocity_mm_s, nl.force_N, 'o', mfc='white', mec='k', mew=1.6,
                ms=size, zorder=6, label='Measured, nonlinear regime')

pages, index = [], []

def fig1(mat):
    b = load('bare_physics', mat)
    for nk, sub in b.groupby('nozzle_key'):
        groups = [(t, g.sort_values('filament_velocity_mm_s')) for t, g in sub.groupby('temp_C') if len(g) >= 2]
        if not groups: continue
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for t, g in groups:
            c = TCMAP((t - 170) / 90)
            lin, nl = g[g.linear], g[~g.linear]
            ax.plot(g.filament_velocity_mm_s, g.force_N, '-', color=c, lw=1.2)
            ax.plot(lin.filament_velocity_mm_s, lin.force_N, 'o', color=c, ms=4, label=f'{t:g}°C measured')
            ax.plot(nl.filament_velocity_mm_s, nl.force_N, 'o', mfc='white', mec=c, ms=4)
            ax.plot(g.filament_velocity_mm_s, g.F_bellini, '--', color=c, lw=1.0, alpha=0.7)
        ax.set_xlabel('Filament velocity (mm/s)'); ax.set_ylabel('Force (N)')
        ax.set_title(f'{mat} — {nozzle_label(sub)}\nsolid line = measured (filled = linear, hollow = nonlinear), '
                     f'dashed = Bellini', fontsize=9.5)
        ax.legend(fontsize=7, frameon=False, loc='upper left')
        fig.tight_layout(); fn = f'fig1style_{mat}_{nk}.png'; fig.savefig(f'{OUT}/{fn}', dpi=130)
        pages.append(fig); index.append(f'{fn} | {mat}, {nk}, all temps | Bellini vs measured')

def fig5(mat):
    P = {a: load(a, mat) for a in APPS}
    b = P['bare_physics']
    for nk, sub in b.groupby('nozzle_key'):
        T = sub.groupby('temp_C').size().idxmax()
        f = lambda d: d[(d.nozzle_key == nk) & (d.temp_C == T)].sort_values('filament_velocity_mm_s')
        g = f(b)
        if len(g) < 2: continue
        fig, ax = plt.subplots(figsize=(9.5, 7))
        measured(ax, g)
        ax.plot(g.filament_velocity_mm_s, g.F_bellini, color=COLOURS['bare_physics'],
                label=f"{LABELS['bare_physics']}  [{mape(g.force_N, g.F_bellini):.0f}%]", **STYLES['bare_physics'])
        for a in APPS[1:]:
            d = f(P[a])
            ax.plot(d.filament_velocity_mm_s, d.F_pred, color=COLOURS[a],
                    label=f"{LABELS[a]}  [{mape(d.force_N, d.F_pred):.0f}%]", **STYLES[a])
        ymax = g.force_N.max() * 1.8   # clip runaway predictions so the data stays readable
        ax.set_ylim(0, ymax)
        ax.set_xlabel('Filament velocity (mm/s)', fontsize=12); ax.set_ylabel('Force (N)', fontsize=12)
        ax.set_title(f'{mat} — {nozzle_label(sub)}, {T:g}°C   (held-out material, LOMO)\n'
                     f'[ ] = median abs. % error on this curve; y-axis clipped at 1.8× max measured', fontsize=11)
        ax.legend(fontsize=9.5, frameon=True, framealpha=0.95, loc='upper left')
        fig.tight_layout(); fn = f'fig5style_{mat}_{nk}_{T:g}C.png'; fig.savefig(f'{OUT}/{fn}', dpi=130)
        pages.append(fig); index.append(f'{fn} | {mat}, {nk}, {T:g}C | all six approaches')

def parity():
    show = ['bare_physics', 'random_forest', 'hybrid_rf', 'hybrid_gp']
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.9), sharex=True, sharey=True)
    r2s = pd.read_csv(f'{RD}/scores_summary.csv').set_index(['region', 'approach'])
    mk = dict(zip(MATS, 'osD^v<>P'))
    cols = plt.cm.tab10(np.arange(8))
    for ax, a in zip(axs, show):
        for i, m in enumerate(MATS):
            d = load(a, m); p = d.F_bellini if a == 'bare_physics' else d.F_pred
            ax.scatter(d.force_N[d.linear], p[d.linear], s=10, marker=mk[m], color=cols[i], alpha=.6, label=m)
            ax.scatter(d.force_N[~d.linear], p[~d.linear], s=10, marker=mk[m], facecolors='none', edgecolors=cols[i], alpha=.6)
        ax.plot([0.3, 300], [0.3, 300], 'k-', lw=1); ax.plot([0.3, 300], [0.36, 360], 'k:', lw=.8); ax.plot([0.3, 300], [0.24, 240], 'k:', lw=.8)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.3, 300); ax.set_ylim(0.3, 300)
        w = r2s.loc[('whole', a)]
        ax.set_title(f"{LABELS[a]}\nR² n-weighted {w.r2_weighted:.2f} | pooled {w.r2_pooled:.2f}", fontsize=9.5)
        ax.set_xlabel('Measured force (N)')
    N = sum(len(load('bare_physics', m)) for m in MATS)
    axs[0].set_ylabel('Predicted force (N)  [held-out]')
    axs[0].legend(fontsize=7, frameon=False, loc='upper left', markerscale=1.5)
    fig.suptitle(f'Predicted vs measured, all {N:,} rows (filled = linear, hollow = nonlinear; dotted = ±20%)', fontsize=11)
    fig.tight_layout(); fig.savefig(f'{OUT}/parity_overview.png', dpi=140)
    pages.insert(0, fig); index.insert(0, 'parity_overview.png | all materials | Bellini, RF, hybrid RF, hybrid GP')

for m in MATS: fig5(m)
for m in MATS: fig1(m)
parity()
with PdfPages(f'{OUT}/gallery_' + os.path.basename(RD.rstrip('/')) + '.pdf') as pdf:
    for f in pages: pdf.savefig(f); plt.close(f)
open(f'{OUT}/_index.txt', 'w').write('\n'.join(index))
print(len(pages), 'figures ->', OUT)
