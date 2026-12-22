"""
Makes the figures from osswald_predictions.csv (run run_osswald.py first) and saves them to figures/.

    summary_table.png           error and typical predicted / measured ratio per material
    <material>__<nozzle>.png    force vs feed rate for one material and nozzle, linear and log axes

Lines: solid = measured (filled point = linear regime, hollow = nonlinear), dashed = Bellini, dotted = Osswald.
Colour = heater temperature.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'figure.max_open_warning': 0, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3})

P = pd.read_csv(os.path.join(HERE, 'osswald_predictions.csv'))
ORDER = ['ABS_NovodurH605', 'ABS_NovodurP2HAT', 'PP_CP393', 'PP_DR7037_01',
         'ABS_COEX', 'PLA_3DEPremium', 'ABS_CycolacMG94', 'PLA_MatterHackers']
LAB = {'Wolff_2024': 'Wolff', 'Serdeczny_2020': 'Serdeczny', 'Quintana_2021': 'Quintana'}
CMAP = plt.get_cmap('OrRd')

def temp_colours(temps):
    """Light (cool) to dark red (hot) within one figure."""
    temps = sorted(temps)
    return {T: CMAP(0.35 + 0.6 * i / max(len(temps) - 1, 1)) for i, T in enumerate(temps)}


def msa(r):  return 100 * (np.exp(np.median(np.abs(np.log(r)))) - 1)
def bias(r): return 100 * (np.exp(np.median(np.log(r))) - 1)


# ---------------------------------------------------------------- summary table
ratio = lambda r: np.exp(np.median(np.log(r)))        # typical predicted / measured
rows = []
for mat in ORDER:
    g = P[P.material == mat]
    rb, ro = g.F_bellini / g.force_N, g.F_osswald / g.force_N
    rows.append([mat, LAB[g.source.iloc[0]], f'{len(g)}',
                 f'{msa(rb):.0f}%', f'{ratio(rb):.2f}', f'{msa(ro):.0f}%', f'{ratio(ro):.2f}'])
fig, ax = plt.subplots(figsize=(11, 3.9))
ax.axis('off')
cols = ['Material', 'Source', 'Points', 'Bellini\nerror', 'Bellini\nratio', 'Osswald\nerror', 'Osswald\nratio']
t = ax.table(cellText=rows, colLabels=cols, loc='upper center', cellLoc='center',
             colWidths=[0.24, 0.13, 0.08, 0.11, 0.11, 0.11, 0.11])
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.9)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor('white')
    if r == 0:
        cell.set_text_props(weight='bold')
        cell.visible_edges = 'B'; cell.set_edgecolor('black')
ax.set_title('Bellini and Osswald against measured force, per material', fontsize=12, pad=10)
fig.text(0.5, 0.02, 'Error = 100·(exp(median |ln(pred/meas)|) − 1).   '
         'Ratio = typical predicted / measured force, exp(median ln(pred/meas)): 1 = perfect, <1 too low, >1 too high.',
         ha='center', fontsize=9)
fig.savefig(os.path.join(OUT, 'summary_table.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------- one figure per material + nozzle
for mat in ORDER:
    gm = P[P.material == mat]
    rb, ro = gm.F_bellini / gm.force_N, gm.F_osswald / gm.force_N
    stats = (f'whole material: Bellini MSA {msa(rb):.0f}% (bias {bias(rb):+.0f}%), '
             f'Osswald MSA {msa(ro):.0f}% (bias {bias(ro):+.0f}%)')
    for nz, g in gm.groupby('nozzle_key'):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
        COL = temp_colours(g.temp_C.unique())
        for T, gt in g.groupby('temp_C'):
            gt = gt.sort_values('v_mm_s'); c = COL[T]
            for ax in (a1, a2):
                ax.plot(gt.v_mm_s, gt.force_N, '-', color=c, lw=1.2)
                ax.plot(gt.v_mm_s[gt.linear], gt.force_N[gt.linear], 'o', color=c, ms=4, label=f'{T:g} °C measured')
                ax.plot(gt.v_mm_s[~gt.linear], gt.force_N[~gt.linear], 'o', mfc='none', mec=c, ms=4)
                ax.plot(gt.v_mm_s, gt.F_bellini, '--', color=c, lw=1)
                ax.plot(gt.v_mm_s, gt.F_osswald, ':', color=c, lw=1.5)
        a1.set_ylim(0, 1.6 * g.force_N.max())
        a1.set_title('linear axis (clipped at 1.6x max measured)', fontsize=9)
        a2.set_yscale('log')
        a2.set_title('log axis (shows Osswald in full)', fontsize=9)
        for ax in (a1, a2):
            ax.set_xlabel('Feed rate (mm/s)'); ax.set_ylabel('Force (N)')
        a1.legend(fontsize=8)
        fig.suptitle(f'{mat} — {nz}: solid = measured (filled linear, hollow nonlinear), '
                     f'dashed = Bellini, dotted = Osswald\n{stats}', fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f'{mat}__{nz}.png'), dpi=150)
        plt.close(fig)

print(f'Saved {len(os.listdir(OUT))} figures to {OUT}')
