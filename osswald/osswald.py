"""
Osswald melt-film model, power-law form of Colon Quintana et al. (2021).

The filament is pressed onto the hot nozzle wall and melts in a thin film of thickness delta.
The force is what it takes to squeeze that film out into the capillary.

Melt velocity and film thickness (Stefan condition):
    U0    = Usz * rho_s / rho_m
    delta = k_m (Th - Tm) / ( rho_s Usz [lam + cp_s (Tm - To)] )

Inlet pressure at the capillary (radius Ri, length Lc):
    p_i = 2 m Lc [ (3n+1)/n * U0 Ro^2 / Ri^((3n+1)/n) ]^n

Pressure in the film for Ri < r < Ro (p = p_i for r < Ri):
    p(r) = p_i + C^n / cos(alpha) * integral_Ri^r (Ro^2/s - s)^n ds
    C    = U0 m^(1/n) (2n+1)/(4n) (delta/2)^(-(2n+1)/n)

Shear stress on the filament:
    tau(r) = m [ U0 (2n+1)/n delta^-2 (Ro^2/r - r) ]^n

Force on the filament:
    Fp = 2 pi integral_0^Ro p r dr,   Ftau = 2 pi integral_Ri^Ro tau r dr
    F  = Fp cos(alpha) - Ftau sin(alpha)

Inputs: m, n = Bellini's power law at the heater temperature (Tf = Th);
To = 70 C (filament pre-heated in the barrel, Colon Quintana's value);
Ro = bore radius; alpha = nozzle wall angle from horizontal = 90 - cone angle / 2.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
import physics as ph

_HERE = os.path.dirname(os.path.abspath(__file__))
THERMAL = pd.read_csv(os.path.join(_HERE, 'osswald_thermal.csv')).set_index('material')
T0_C = 70.0     # filament temperature on reaching the melt film, C (Colon Quintana)


def osswald_core(Usz, m, n, Ro, Ri, Lc, alpha_deg, rho_s, rho_m, k_m, cp_s, lam, Th, Tm, To=T0_C, nr=800):
    """Osswald force (N). SI units, filament speed Usz in m/s, temperatures in C."""
    a = np.radians(alpha_deg)
    U0 = Usz * rho_s / rho_m
    delta = k_m * (Th - Tm) / (rho_s * Usz * (lam + cp_s * (Tm - To)))
    C = U0 * m ** (1 / n) * (2 * n + 1) / (4 * n) * (delta / 2) ** (-(2 * n + 1) / n)
    p_i = 2 * m * Lc * ((3 * n + 1) / n * U0 * Ro ** 2 / Ri ** ((3 * n + 1) / n)) ** n

    r = np.linspace(Ri, Ro, nr)
    g = (Ro ** 2 / r - r) ** n
    I = np.concatenate([[0.0], np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(r))])   # integral_Ri^r g ds
    p = p_i + C ** n / np.cos(a) * I
    Fp = 2 * np.pi * (p_i * Ri ** 2 / 2 + np.trapezoid(p * r, r))   # inner disc r < Ri + film
    tau = m * (U0 * (2 * n + 1) / n * delta ** -2 * (Ro ** 2 / r - r)) ** n
    Ft = 2 * np.pi * np.trapezoid(tau * r, r)
    return Fp * np.cos(a) - Ft * np.sin(a)


def osswald_force(mat, nozzle_key, T, v_mm_s):
    """Osswald force (N) for one measured point, using the same viscosity and geometry as Bellini."""
    p, th = ph.MATERIALS.loc[mat], THERMAL.loc[mat]
    g, gr = ph.geometry(nozzle_key), ph.GEOMETRY.loc[nozzle_key]
    K, n = ph.power_law(mat, T)
    return osswald_core(v_mm_s * 1e-3, K, n, g['D_N'] / 2, g['D_out'] / 2, g['L_cap'],
                        90 - gr.cone_angle_full_deg / 2, p.rho_solid, p.rho_melt,
                        th.k_melt_W_mK, th.cp_solid_J_kgK, th.latent_heat_J_kg, T, th.Tm_C)
