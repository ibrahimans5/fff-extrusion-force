"""
run_lomo.py -- leave-one-material-out (LOMO) cross-validation, 8 materials, full force range.

APPROACHES:
  bare_physics   Bellini three-zone force alone (physics.py), no learning
  svr            SVR on ln F, no physics
  blackbox_gpr   GPR on ln F, no physics
  random_forest  RF on ln F, no physics
  hybrid_gp      F_bellini * exp(GPR on the residual ln(F / F_bellini))
  hybrid_rf      F_bellini * exp(RF on the residual)

Every fold trains on the 7 other materials with the same 7 features. Hyperparameters are chosen
per fold by an inner leave-one-material-out loop over the training materials only.
Finished folds are reused on rerun (delete results/full_tuned to start fresh).

USAGE:  python run_lomo.py      -> results/full_tuned/<approach>__<material>__predictions.csv
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as C
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset

RESULTS_DIR = 'results/full_tuned'
os.makedirs(RESULTS_DIR, exist_ok=True)

FEATURES = ['temp_C', 'nozzle_mm', 'filament_velocity_mm_s', 'shear_rate_s_inv', 'log_eta',
            'capillary_LD', 'L_barrel']
MATERIALS = ['ABS_COEX', 'PLA_3DEPremium', 'ABS_CycolacMG94', 'PLA_MatterHackers',
             'ABS_NovodurH605', 'ABS_NovodurP2HAT', 'PP_CP393', 'PP_DR7037_01']
APPROACHES = ['bare_physics', 'svr', 'blackbox_gpr', 'random_forest', 'hybrid_gp', 'hybrid_rf']
OUT_COLS = ['material', 'source', 'temp_C', 'nozzle_key', 'nozzle_mm', 'hotend', 'filament_velocity_mm_s',
            'force_N', 'F_bellini', 'F_pred', 'linear']


def split(df, held_out):
    """One rule for every fold: train on all 7 other materials, same features for everyone."""
    return df[df.material != held_out], df[df.material == held_out], FEATURES


# Hyperparameter grids (change 4). First entry = the untuned default.
GRIDS = {
    'rf': [dict(min_samples_leaf=l, max_features=f) for l in (1, 5, 20) for f in (1.0, 0.33)],
    'svr': [dict(C=c, epsilon=e) for c in (100, 10, 1) for e in (0.05, 0.1)],
    'gp': [dict(kernel=k) for k in ('rbf', 'matern25', 'matern15')],
}
INNER_GP_ROWS = 400


def make_kernel(name, d):
    base = {'rbf': RBF(np.ones(d), (1e-2, 1e3)),
            'matern25': Matern(np.ones(d), (1e-2, 1e3), nu=2.5),
            'matern15': Matern(np.ones(d), (1e-2, 1e3), nu=1.5)}[name]
    return C(1.0, (1e-2, 1e3)) * base + WhiteKernel(1e-2, (1e-6, 1e1))


def fit_predict(kind, Xtr, ytr, Xte, hp=None):
    """Returns (prediction, std or None). Scaling fitted on the training fold only."""
    hp = hp or GRIDS[kind][0]
    if kind == 'rf':
        return RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1, **hp).fit(Xtr, ytr).predict(Xte), None
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if kind == 'svr':
        return SVR(kernel='rbf', gamma='scale', **hp).fit(Xtr, ytr).predict(Xte), None
    gp = GaussianProcessRegressor(make_kernel(hp['kernel'], Xtr.shape[1]), normalize_y=True,
                                  n_restarts_optimizer=0, random_state=0)
    return gp.fit(Xtr, ytr).predict(Xte, return_std=True)


def choose_hp(kind, train, feats, hybrid):
    """Inner leave-one-material-out over the training materials only. Objective: n-weighted mean
    of each inner material's median |ln(F_pred/F)|."""
    scores = []
    for hp in GRIDS[kind]:
        errs, ns = [], []
        for m in train.material.unique():
            tr, te = train[train.material != m], train[train.material == m]
            if kind == 'gp' and len(tr) > INNER_GP_ROWS:
                tr = tr.sample(INNER_GP_ROWS, random_state=0)
            y = tr.res.values if hybrid else tr.log_F.values
            pred, _ = fit_predict(kind, tr[feats].values, y, te[feats].values, hp)
            lp = np.log(te.F_bellini.values) + pred if hybrid else pred
            errs.append(np.median(np.abs(lp - te.log_F.values))); ns.append(len(te))
        scores.append(np.average(errs, weights=ns))
    i = int(np.argmin(scores))
    return GRIDS[kind][i], scores


def run_fold(df, approach, material):
    path = f'{RESULTS_DIR}/{approach}__{material}__predictions.csv'
    if os.path.exists(path):
        return
    train, test, feats = split(df, material)
    t0 = time.time()
    out = test.copy()
    if approach == 'bare_physics':
        out['F_pred'] = test.F_bellini
    else:
        kind = {'svr': 'svr', 'blackbox_gpr': 'gp', 'random_forest': 'rf', 'hybrid_gp': 'gp', 'hybrid_rf': 'rf'}[approach]
        hybrid = approach.startswith('hybrid')
        y = train.res.values if hybrid else train.log_F.values
        hp, sc = choose_hp(kind, train, feats, hybrid)
        with open(f'{RESULTS_DIR}/tuning_choices.csv', 'a') as f:
            f.write(f'{approach},{material},"{hp}",' + ';'.join(f'{x:.4f}' for x in sc) + '\n')
        pred, std = fit_predict(kind, train[feats].values, y, test[feats].values, hp)
        out['F_pred'] = test.F_bellini.values * np.exp(pred) if hybrid else np.exp(pred)
        if approach == 'hybrid_gp':                       # for the calibration check in score.py
            out['res_pred'], out['res_std'] = pred, std
    cols = OUT_COLS + (['res', 'res_pred', 'res_std'] if approach == 'hybrid_gp' else [])
    out[cols].to_csv(path, index=False)
    e = np.median(np.abs(out.F_pred / out.force_N - 1)) * 100
    print(f'  {approach:14s} {material:18s} n={len(out):4d}  median err {e:5.1f}%  ({time.time() - t0:.0f}s)')


def main():
    df = dataset.build()
    print(f'{len(df)} rows ({int(df.linear.sum())} linear), {df.material.nunique()} materials -> {RESULTS_DIR}')
    for a in APPROACHES:
        for m in MATERIALS:
            run_fold(df, a, m)


if __name__ == '__main__':
    main()
