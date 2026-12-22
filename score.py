"""
score.py -- every metric for one LOMO results folder.

USAGE:  python score.py

All metrics are on HELD-OUT predictions (the material scored was not in training), for three
row sets: whole range, linear rows, nonlinear rows (regime label from dataset.py, fixed rule,
never used in training).

PRIMARY METRIC (fixed 22 Nov 2026, CHANGES.md "reporting change"):
  median symmetric accuracy  MSA = 100 * (exp(median |ln(F_pred/F)|) - 1)      [%, lower is better]
  (Morley, Brito & Welling 2018, Space Weather 16, 69-88). Treats 2x too high and 2x too low alike.
Secondary, per material:
  bias  = 100 * (exp(median ln(F_pred/F)) - 1)  [%; + = predicts too high]
  median absolute % error (APE), % of rows within +/-20 %,
  R2 in newtons, R2 on ln F (each needs >= 5 rows).
Aggregates over held-out materials:
  n-weighted mean (headline), macro mean (every material equal), worst material,
  pooled over all rows (inflated by between-material spread; secondary).
Breakdowns (descriptive; few materials per lab, report n): per lab, per lab x regime.

OUTPUT (into the results folder):
  scores_summary.csv  scores_per_material.csv  scores_per_lab.csv  gp_calibration.csv
"""
import pandas as pd, numpy as np, glob, os, sys

ORDER = ['bare_physics', 'svr', 'blackbox_gpr', 'random_forest', 'hybrid_rf', 'hybrid_gp']
REGIONS = ['whole', 'linear', 'nonlinear']
MIN_R2_ROWS = 5
NUM = ['msa', 'bias', 'median_ape', 'within_20', 'r2', 'r2_log']


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < MIN_R2_ROWS:
        return np.nan
    sst = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - p) ** 2).sum() / sst if sst > 0 else np.nan


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) == 0:
        return dict(n=0, **{k: np.nan for k in NUM})
    q = np.log(p / y)
    return dict(n=len(y),
                msa=100 * (np.exp(np.median(np.abs(q))) - 1),
                bias=100 * (np.exp(np.median(q)) - 1),
                median_ape=100 * np.median(np.abs(p / y - 1)),
                within_20=100 * np.mean(np.abs(p / y - 1) <= 0.2),
                r2=r2(y, p), r2_log=r2(np.log(y), np.log(p)))


def subsets(d):
    return [('whole', d), ('linear', d[d.linear]), ('nonlinear', d[~d.linear])]


def load_all(rd):
    out = []
    for f in sorted(glob.glob(f'{rd}/*__predictions.csv')):
        app = os.path.basename(f).split('__')[0]
        d = pd.read_csv(f)
        d['approach'] = app
        d['pred'] = d.F_bellini if app == 'bare_physics' else d.F_pred
        out.append(d)
    return pd.concat(out, ignore_index=True)


def wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = ~np.isnan(x)
    return np.average(x[ok], weights=w[ok]) if ok.any() else np.nan


def aggregate(per, group):
    rows = []
    for key, g in per.groupby(group):
        r = dict(zip(group, key if isinstance(key, tuple) else (key,)), n=g.n.sum(), materials=len(g))
        for k in NUM:
            r[k] = wmean(g[k], g.n)
        r.update(msa_macro=g.msa.mean(), msa_worst=g.msa.max(), bias_macro=g.bias.mean(),
                 r2_weighted=r['r2'], r2_median=g.r2.median(), r2_worst=g.r2.min(),
                 worst_material_ape=g.median_ape.max())
        rows.append(r)
    return pd.DataFrame(rows)


def per_material(P):
    return pd.DataFrame([dict(approach=a, source=g.source.iloc[0], material=m, region=r, **metrics(s.force_N, s.pred))
                         for (a, m), g in P.groupby(['approach', 'material']) for r, s in subsets(g) if len(s)])


def summarise(P):
    per = per_material(P)
    summ = aggregate(per, ['region', 'approach'])
    pooled = {(r, a): metrics(s.force_N, s.pred) for a, g in P.groupby('approach') for r, s in subsets(g)}
    for k in ('msa', 'r2', 'r2_log'):
        summ[f'{k}_pooled'] = [pooled[(r, a)][k] for r, a in zip(summ.region, summ.approach)]
    summ['_o'] = summ.approach.map(lambda a: ORDER.index(a) if a in ORDER else 99)
    summ['_r'] = summ.region.map(REGIONS.index)
    summ = summ.sort_values(['_r', '_o']).drop(columns=['_o', '_r'])
    lab = aggregate(per, ['source', 'region', 'approach'])
    return per, summ, lab


def main(rd):
    P = load_all(rd)
    apps = [a for a in ORDER if a in P.approach.unique()]
    per, summ, lab = summarise(P)
    per.to_csv(f'{rd}/scores_per_material.csv', index=False)
    summ.to_csv(f'{rd}/scores_summary.csv', index=False)
    lab.to_csv(f'{rd}/scores_per_lab.csv', index=False)

    gp = P[P.approach == 'hybrid_gp']
    cov = None
    if 'res_std' in gp and gp.res_std.notna().any():
        cov = pd.DataFrame([dict(material=m, n=len(g),
                                 coverage_95=(np.abs(g.res - g.res_pred) <= 1.96 * g.res_std).mean() * 100,
                                 mean_std=g.res_std.mean()) for m, g in gp.groupby('material')])
        cov.to_csv(f'{rd}/gp_calibration.csv', index=False)

    pd.set_option('display.width', 220)
    cols = ['approach', 'n', 'msa', 'msa_macro', 'msa_worst', 'bias', 'within_20', 'median_ape', 'r2', 'r2_log', 'msa_pooled']
    for r in REGIONS:
        print(f'\n=== {r}: n-weighted over held-out materials (msa = median symmetric accuracy %, lower is better) ===')
        print(summ[summ.region == r][cols].round(2).to_string(index=False))
    for r in REGIONS:
        w = lab[lab.region == r]
        print(f'\n=== per lab, {r}: msa % (n rows) ===')
        t = w.pivot(index='approach', columns='source', values='msa').reindex(apps).round(1)
        n = w.pivot(index='approach', columns='source', values='n').reindex(apps)
        print(t.astype(str).where(n.isna(), t.astype(str) + ' (' + n.astype('Int64').astype(str) + ')').to_string())
    print('\n=== per material, whole range, msa % ===')
    print(per[per.region == 'whole'].pivot(index='approach', columns='material', values='msa').reindex(apps).round(1).to_string())
    if cov is not None:
        print(f'\nhybrid GP 95% interval coverage (n-weighted): {np.average(cov.coverage_95, weights=cov.n):.1f}%')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/full_tuned')
