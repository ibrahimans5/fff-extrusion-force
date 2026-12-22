"""
dataset.py -- builds the model table from the raw source tables.

Inputs (data/):
  measurements.csv          measured force vs feed rate, all sources (raw only)
  geometry.csv              nozzle dimensions, keyed by nozzle_key
  materials.csv             rheology / thermal parameters with provenance
  wolff_vkrit_published.csv Wolff's published critical feed rates (digitised)

Everything else is computed here: melt flow, shear rate, viscosity, Bellini
force, residual, and linear / nonlinear regime labels.

Regime labels
  * Wolff: his published v_krit; a row is linear if v <= v_krit.
  * Serdeczny, Quintana: two-sided regression (Wolff / Nienhaus Eq. 21) with a
    guard -- F-test (two lines vs one, p < 0.05), upper slope steeper, v_krit
    inside the measured range. First-drop rule: a force drop >= 1 N with
    rising feed rate marks instability; only points before it are classified,
    points from the drop on are nonlinear. Curves with < 6 points: all linear.
Buckled points were removed from measurements.csv.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import physics as ph

HERE = os.path.dirname(os.path.abspath(__file__))
DROP_N = 1.0
ALPHA = 0.05


def _onset(v, F):
    """Two-sided regression v_krit with significance guard. Returns (v_krit or nan, p)."""
    if len(v) < 6:
        return np.nan, np.nan
    r2 = lambda x, y, p: 1 - ((y - np.polyval(p, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    best = None
    for j in range(3, len(v) - 2):
        p1, p2 = np.polyfit(v[:j], F[:j], 1), np.polyfit(v[j:], F[j:], 1)
        s = r2(v[:j], F[:j], p1) + r2(v[j:], F[j:], p2)
        if best is None or s > best[0]:
            best = (s, j, p1, p2)
    _, j, p1, p2 = best
    vk = (p2[1] - p1[1]) / (p1[0] - p2[0]) if p1[0] != p2[0] else np.nan
    rss1 = ((F - np.polyval(np.polyfit(v, F, 1), v)) ** 2).sum()
    rss2 = ((F[:j] - np.polyval(p1, v[:j])) ** 2).sum() + ((F[j:] - np.polyval(p2, v[j:])) ** 2).sum()
    pval = 1 - stats.f.cdf(((rss1 - rss2) / 2) / (rss2 / (len(v) - 4)), 2, len(v) - 4)
    ok = p2[0] > p1[0] and v.min() < vk < v.max() and pval < ALPHA
    return (vk if ok else np.nan), pval


def label_regimes(m):
    m = m.copy()
    vk_pub = pd.read_csv(os.path.join(HERE, 'data', 'wolff_vkrit_published.csv'))
    m = m.merge(vk_pub[['material', 'nozzle_key', 'temp_C', 'vkrit_mm_min']], how='left',
                on=['material', 'nozzle_key', 'temp_C'])
    for _, g in m.groupby(['material', 'nozzle_key', 'temp_C']):
        if g.source.iloc[0] == 'Wolff_2024':
            m.loc[g.index, 'linear'] = g.v_mm_min <= g.vkrit_mm_min
            continue
        g = g.sort_values('v_mm_min')
        v, F = g.v_mm_min.values.astype(float), g.force_N.values
        drops = np.where(np.diff(F) <= -DROP_N)[0]
        cut = drops[0] + 1 if len(drops) else len(v)
        vk, _ = _onset(v[:cut], F[:cut])
        lin = (v <= vk) if np.isfinite(vk) else np.arange(len(v)) < cut
        lin[cut:] = False
        m.loc[g.index, 'linear'] = lin
        m.loc[g.index, 'vkrit_mm_min'] = vk
    m['linear'] = m.linear.astype(bool)
    return m


def build():
    m = pd.read_csv(os.path.join(HERE, 'data', 'measurements.csv'))
    m = label_regimes(m.reset_index(drop=True))
    mat, geo = ph.MATERIALS, ph.GEOMETRY

    m['filament_velocity_mm_s'] = m.v_mm_min / 60
    m['flow_rate_mm3_s'] = [ph.melt_flow(a, v) * 1e9 for a, v in zip(m.material, m.filament_velocity_mm_s)]
    m['nozzle_mm'] = geo.loc[m.nozzle_key, 'D_out'].values
    m['hotend'] = geo.loc[m.nozzle_key, 'hotend'].values
    m['L_barrel'] = geo.loc[m.nozzle_key, 'L_liq'].values
    m['capillary_LD'] = (geo.loc[m.nozzle_key, 'L_cap'] / geo.loc[m.nozzle_key, 'D_out']).round(3).values
    m['shear_rate_s_inv'] = 4 * m.flow_rate_mm3_s / (np.pi * (m.nozzle_mm / 2) ** 3)   # apparent wall rate
    m['log_eta'] = np.log([float(ph.viscosity(a, gd, T)) for a, gd, T in zip(m.material, m.shear_rate_s_inv, m.temp_C)])

    m['F_bellini'] = [ph.bellini_force(a, k, T, v) for a, k, T, v in
                      zip(m.material, m.nozzle_key, m.temp_C, m.filament_velocity_mm_s)]
    m['res'] = np.log(m.force_N / m.F_bellini)
    m['log_F'] = np.log(m.force_N)
    return m
