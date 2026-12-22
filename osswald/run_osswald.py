"""
Runs Bellini and Osswald on every measured point.

Saves:
    osswald_predictions.csv   measured, Bellini and Osswald force for every point
    osswald_summary.csv       accuracy per material

Accuracy, with ratio = predicted / measured:
    MSA  = 100 * (exp(median |ln ratio|) - 1)    typical error, %
    bias = 100 * (exp(median  ln ratio ) - 1)    typical over (+) or under (-) prediction, %
"""
import os
import numpy as np
import pandas as pd
from osswald import osswald_force, osswald_core   # also puts the repo root on the path
import physics as ph
from dataset import label_regimes

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

def msa(r):  return 100 * (np.exp(np.median(np.abs(np.log(r)))) - 1)
def bias(r): return 100 * (np.exp(np.median(np.log(r))) - 1)

# Check against Colon Quintana's own model curve (Fig. 13): ABS MG94, 200 C, 2.5 mm/s,
# his settings Tm = Tg = 104.5 C and To = 70 C. His curve gives about 15 N.
chk = osswald_core(2.5e-3, 4.977e4, 0.2847, 1.97e-3 / 2, 0.2e-3, 1.0e-3, 56.31, 1060, 954,
                   0.17, 1381, 0, 200, 104.5, To=70)
print(f'Check vs Colon Quintana Fig. 13: {chk:.1f} N (paper ~15 N)\n')

M = label_regimes(pd.read_csv(os.path.join(ROOT, 'data', 'measurements.csv')))
M['v_mm_s'] = M.v_mm_min / 60
M['F_bellini'] = [ph.bellini_force(r.material, r.nozzle_key, r.temp_C, r.v_mm_s) for r in M.itertuples()]
M['F_osswald'] = [osswald_force(r.material, r.nozzle_key, r.temp_C, r.v_mm_s) for r in M.itertuples()]
M.to_csv(os.path.join(HERE, 'osswald_predictions.csv'), index=False)

rows = []
for mat, g in M.groupby('material', sort=False):
    rb, ro = g.F_bellini / g.force_N, g.F_osswald / g.force_N
    rows.append(dict(material=mat, source=g.source.iloc[0], n=len(g),
                     bellini_MSA=round(msa(rb)), bellini_bias=round(bias(rb)),
                     osswald_MSA=round(msa(ro)), osswald_bias=round(bias(ro)),
                     osswald_ratio_min=round(ro.min(), 2), osswald_ratio_max=round(ro.max(), 2)))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(HERE, 'osswald_summary.csv'), index=False)
print(T.to_string(index=False))
