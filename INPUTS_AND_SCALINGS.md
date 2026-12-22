# Every input and every transform

Nothing below is fitted to, tuned on, or chosen using measured force, except the ML models'
own training on the training materials (target ln F or the residual).

## 1. Bellini prior (physics.py) — no free parameters
- Melt flow Q = v × A_F × (rho_solid / rho_melt); A_F = π (1.75 mm)² / 4; densities from materials.csv.
- Power-law tube flow (Rabinowitsch): gdot_w = (3n+1)/(4n) × 4Q/(π R³); dP/dz = 2 K gdot_w^n / R.
- Summed over barrel (length L_liq, diameter D_N), cone (integrated over 40 slices between D_N and
  D_out, length L_con given or from the cone angle) and capillary (L_cap, D_out). Force F = ΔP × A_F.
- Temperature: K(T) = K_ref × aT^n, aT by each source's own shift (WLF in ln, WLF in log10, or
  Arrhenius); Serdeczny only: × T/Tref in kelvin, as in his Eq. 2. Serdeczny's pressure factor aP is
  not used (it was estimated from force).
- Wolff: his Carreau-WLF viscosity (Tab. 5-1), approximated by a power law fitted over 10–1000 1/s
  (a fit to viscosity, not to force).
- Geometry from the papers' tables; Quintana's 56.31° is the cone wall-to-horizontal angle
  (full cone angle 67.38°).

## 2. Features (dataset.py) — 7, identical for every fold
temp_C; nozzle_mm = D_out; filament_velocity_mm_s; shear_rate_s_inv = 4Q/(π (D_out/2)³);
log_eta = ln η(shear_rate_s_inv, T) from each source's viscosity model; capillary_LD = L_cap / D_out;
L_barrel = L_liq. Every fold trains on all 7 other materials.
Not used: the linear/nonlinear label, source name, polymer class, per-material constants.

## 3. Targets and back-transforms
- SVR / GPR / RF: target ln F; prediction F = exp(model output).
- Hybrid GP / hybrid RF: target ln(F_measured / F_bellini); prediction F = F_bellini × exp(model output).
  exp(output) is the only multiplier applied to Bellini, and it is learned from other materials.
- StandardScaler on the features for SVR and both GPs, fitted on the training materials only. RF unscaled.
- GP normalize_y = True (training-fold mean and standard deviation of the target).

## 4. Hyperparameters — chosen per fold by an inner leave-one-material-out loop (training materials only)
Objective: n-weighted mean over inner held-out materials of the median |ln(F_pred / F)|.
- RF and hybrid RF: 300 trees; min_samples_leaf {1, 5, 20} × max_features {1.0, 0.33}.
- SVR: RBF kernel, gamma 'scale'; C {100, 10, 1} × epsilon {0.05, 0.1}.
- GPR and hybrid GP: constant × {RBF, Matérn 2.5, Matérn 1.5} with one length-scale per feature,
  + white noise; kernel parameters by maximum likelihood; inner fits on a 400-row random subsample.

## 5. Uses of force outside training (do not affect predictions)
- Linear/nonlinear label (Wolff: his published v_krit; others: two-line regression with F-test plus
  a ≥ 1 N force-drop rule): only for splitting scores and marking plot points.

## 6. Metrics
See README.md and score.py: median symmetric accuracy (primary), bias, % within ±20 %, median APE,
R² in newtons and on ln F, per material, n-weighted, macro, worst, pooled.
