# Osswald melt-film model

Compares the Osswald et al. (2018) melt-film model, in Colón Quintana et al.'s (2021) power-law form, with Bellini and the measured force for all 8 materials. Uses the repository's `physics.py`, `dataset.py` and `data/`.

    python osswald/run_osswald.py     # predictions and per-material summary
    python osswald/plot_osswald.py    # figures to osswald/figures/

The implementation reproduces Colón Quintana's own model curve (Fig. 13a: ABS, 200 °C, 2.5 mm/s, about 15 N; this code gives 15.4 N).

Inputs: viscosity and geometry as for Bellini; melting temperature, conductivity, heat capacity and latent heat per material in `osswald_thermal.csv`, with sources.

Assumed inputs: filament temperature on reaching the melt film To = 70 °C (Colón Quintana's value, from barrel pre-heating); Tm = Tg + 40 °C for ABS; Tg 105 °C for ABS COEX (not reported); latent heat 0 for the PP grades (not given separately by Wolff).
