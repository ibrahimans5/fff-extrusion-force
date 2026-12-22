"""
physics.py -- Bellini three-zone pressure-drop prior and melt viscosity.

All parameters are read from data/materials.csv and data/geometry.csv; nothing
numeric about a material or nozzle lives in this file.

Conventions (quote these in the methods):
  * Zones: liquefier/barrel (radius D_N/2, length L_liq), conical contraction
    (length L_con, given or derived from the full cone angle), capillary
    (radius D_out/2, length L_cap). Isothermal, fully molten, no slip
    (Bellini 2004; Wolff Eq. 7-10; Serdeczny Eq. 5-9).
  * Tube flow of a power-law fluid: gdot_w = (3n+1)/(4n) * 4Q/(pi R^3),
    dP/dz = 2 K gdot_w^n / R. Cone: dP/dz integrated over R(z) (lubrication).
  * Melt volume flow Q = v * pi D_F^2/4 * rho_solid/rho_melt  (D_F = 1.75 mm).
  * Force F = dP_total * pi D_F^2/4.
  * Temperature shift aT: WLF (ln or log10 as the source writes it) or
    Arrhenius, relative to the source's Tref.
      - power-law sources (Serdeczny, Quintana): K(T) = K_ref * aT^n
        [* (T/Tref) in K, Serdeczny Eq. 2]  -- horizontal TTS shift.
      - Wolff: eta = Carreau-I(gdot) * aT (his Eq. 25); for Bellini a power law
        is fitted to that curve over 10-1000 1/s (his stated relevant range).
  * No force-derived parameter enters this module (Serdeczny's pressure
    factor aP is deliberately excluded).
"""
import os
import numpy as np
import pandas as pd

D_F = 1.75e-3
A_F = np.pi * D_F ** 2 / 4
PL_FIT_RANGE = (10.0, 1000.0)
_HERE = os.path.dirname(os.path.abspath(__file__))
MATERIALS = pd.read_csv(os.path.join(_HERE, 'data', 'materials.csv')).set_index('material')
GEOMETRY = pd.read_csv(os.path.join(_HERE, 'data', 'geometry.csv')).set_index('nozzle_key')


# ---------------------------------------------------------------- rheology
def shift_factor(mat, T):
    p = MATERIALS.loc[mat]; dT = T - p.Tref_C
    if p['shift'] == 'wlf_ln':
        return np.exp(-p.C1 * dT / (p.C2 + dT))
    if p['shift'] == 'wlf_log10':
        return 10 ** (-p.C1 * dT / (p.C2 + dT))
    if p['shift'] == 'arrhenius':
        return np.exp(-p.Ea_J_mol / 8.314 * (1 / (p.Tref_C + 273.15) - 1 / (T + 273.15)))
    raise ValueError(p['shift'])

def viscosity(mat, gdot, T):
    """Melt viscosity (Pa s) from the source's own model."""
    p = MATERIALS.loc[mat]
    if p.rheo_model == 'carreau_wlf':
        return p.A / (1 + p.B * gdot) ** p.C * shift_factor(mat, T)
    K, n = power_law(mat, T)
    return K * np.asarray(gdot, float) ** (n - 1)

def power_law(mat, T):
    """(K [Pa s^n], n) used by Bellini at temperature T."""
    p = MATERIALS.loc[mat]
    if p.rheo_model == 'carreau_wlf':
        g = np.logspace(np.log10(PL_FIT_RANGE[0]), np.log10(PL_FIT_RANGE[1]), 60)
        s, i = np.polyfit(np.log(g), np.log(viscosity(mat, g, T)), 1)
        return np.exp(i), s + 1.0
    K = p.K_ref * shift_factor(mat, T) ** p.n
    if p.T_over_Tref:
        K *= (T + 273.15) / (p.Tref_C + 273.15)
    return K, p.n


# ---------------------------------------------------------------- geometry
def geometry(nozzle_key):
    """Nozzle dimensions in metres."""
    g = GEOMETRY.loc[nozzle_key]
    L_con = g.L_con if pd.notna(g.L_con) else (g.D_N - g.D_out) / 2 / np.tan(np.radians(g.cone_angle_full_deg / 2))
    return dict(D_N=g.D_N * 1e-3, D_out=g.D_out * 1e-3, L_liq=g.L_liq * 1e-3, L_con=L_con * 1e-3, L_cap=g.L_cap * 1e-3)


# ---------------------------------------------------------------- Bellini
def dpdz_powerlaw(R, Q, K, n):
    gw = (3 * n + 1) / (4 * n) * 4 * Q / (np.pi * R ** 3)
    return 2 * K * gw ** n / R

def melt_flow(mat, v_mm_s):
    p = MATERIALS.loc[mat]
    return v_mm_s * 1e-3 * A_F * p.rho_solid / p.rho_melt          # m^3/s

def bellini_force(mat, nozzle_key, T, v_mm_s, ncone=40):
    """Bellini three-zone force (N): barrel + cone (integrated over ncone slices) + capillary."""
    K, n = power_law(mat, T)
    g, Q = geometry(nozzle_key), melt_flow(mat, v_mm_s)
    RB, Ri = g['D_N'] / 2, g['D_out'] / 2
    z = np.linspace(0, g['L_con'], ncone)
    Rz = RB - (RB - Ri) * z / g['L_con']
    dp = (dpdz_powerlaw(RB, Q, K, n) * g['L_liq']                    # barrel
          + np.trapezoid(dpdz_powerlaw(Rz, Q, K, n), z)              # cone
          + dpdz_powerlaw(Ri, Q, K, n) * g['L_cap'])                 # capillary
    return dp * A_F
