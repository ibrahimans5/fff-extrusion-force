# fff-extrusion-force

Predicting the force needed to push filament through an FFF (3D printer) nozzle, for a material the model has never seen, from its melt rheology and the print settings.

This is my MSc thesis project (Manchester Metropolitan University). Extrusion force limits how fast a part can be printed. If the filament is fed too fast, the force rises steeply because the plastic can't melt in time. A classic flow model (Bellini et al. 2004) gets the order of magnitude but not the numbers, and plain machine learning has no physics to fall back on for a new material. My model uses Bellini's prediction as a starting point and trains a random forest to correct it.

## Key results

- **The hybrid (Bellini + random forest) is the most accurate model on unseen materials:** typical error 21 %, against 29 % for a random forest with no physics and 34 % for an SVR.
- **No material is badly missed:** the worst held-out material has 38 % error (plain random forest: 62 %).
- **Bellini on its own is about 3x too low**, because it assumes the filament is fully molten at the heater temperature.
- **In the linear regime the hybrid is clearly best (16 % error).** At high feed rates, where melting limits the flow, the plain random forest does better (21 % vs 39 %), because Bellini has no melting physics for the hybrid to build on.
- **Every prediction is for a material the model never trained on.** A random train/test split within one material's data, used in some FFF machine-learning studies (e.g. Liu et al. 2023), is a much easier test.

![summary](figures/summary.png)

*Predicted against measured force for every held-out point. Grey band: ±20 %.*

## Background

The force needed to extrude filament rises roughly linearly with feed rate, then sharply once the filament can't melt fast enough. Bellini's three-zone model treats the nozzle as three tubes (barrel, cone, capillary) filled with fully molten polymer and gives the pressure drop from the melt viscosity. It has no fitted parameters, but it ignores melting, so it underpredicts.

The question I wanted to answer: given a new filament's rheology and the nozzle geometry, can you predict its extrusion force without printing it first?

![example curve](figures/example_curve.png)

*One measured curve, predicted by models that never saw this material. Bellini is too low throughout and misses the steep rise once melting can't keep up; the hybrid follows both parts. Error for this curve in brackets.*

## Data

1,612 force measurements, 8 materials, 3 independent studies:

| Source | Materials | Points |
|---|---|---|
| Wolff (2024), dissertation, Universität Paderborn | ABS Novodur H605, P2H-AT; PP CP393, DR7037.01 | 1,324 |
| Serdeczny et al. (2020), Additive Manufacturing | ABS (COEX), PLA (3D Premium) | 215 |
| Colón Quintana et al. (2021), Additive Manufacturing | ABS (Cycolac MG94), PLA (MatterHackers) | 73 |

Rheology, densities and nozzle geometry come from each paper's own tables. Force curves were digitised from the published figures.

## How it works

| Step | File | What it does |
|---|---|---|
| 1 | `physics.py` | melt viscosity and the Bellini three-zone force |
| 2 | `dataset.py` | the 7 inputs, Bellini force, the correction target, linear/nonlinear label |
| 3 | `run_lomo.py` | six models, leave-one-material-out with nested tuning |
| 4 | `score.py` | all metrics |
| 5 | `plots.py`, `summary_figure.py` | figures (`summary_figure.py` makes the two in this README) |

**Models:** Bellini alone; SVR, Gaussian process and random forest on ln F (no physics); and two hybrids, which predict F = F_Bellini × exp(correction), with the correction learned from ln(F_measured / F_Bellini).

**Inputs (same for every model):** temperature, nozzle exit diameter, feed rate, wall shear rate, ln viscosity, capillary length/diameter, liquefier length.

**Test:** each material is held out in turn, and the models are trained on the other 7. Settings are tuned inside each fold by a second leave-one-material-out loop on the training materials only, so the held-out material never influences any choice.

**No force data goes into Bellini.** It uses only the published rheology and geometry, so "Bellini alone vs hybrid" is a fair comparison. Every input and transform is listed in [`INPUTS_AND_SCALINGS.md`](INPUTS_AND_SCALINGS.md).

## Results

Error is the median symmetric accuracy, 100·(exp(median |ln(pred/meas)|) − 1) (Morley et al. 2018), per held-out material, weighted by its number of points.

| Model | Error | Linear | Nonlinear | Worst material | R² (ln F) |
|---|---|---|---|---|---|
| Bellini alone | 328 % | 86 % | 798 % | 659 % | −0.58 |
| SVR | 34 % | 47 % | 27 % | 68 % | 0.87 |
| Gaussian process | 39 % | 32 % | 49 % | 120 % | 0.77 |
| Random forest | 29 % | 42 % | 21 % | 62 % | 0.90 |
| **Hybrid RF** | **21 %** | **16 %** | 39 % | **38 %** | 0.89 |
| Hybrid GP | 33 % | 25 % | 53 % | 69 % | 0.86 |

**Why the hybrid struggles at high feed rates.** In the nonlinear regime the force is limited by heat transfer, which Bellini doesn't model. So the correction the hybrid has to learn varies more between materials than the force itself does (spread of 2.3 vs 1.3 in ln units), and the plain random forest has an easier job.

Every measured curve with all models' predictions is in [`figures/gallery_full_tuned/`](figures/gallery_full_tuned/).

## Extension: Osswald melt-film model

I also tested the Osswald et al. (2018) melt-film model, in Colón Quintana's power-law form, as an alternative to Bellini. My implementation reproduces Quintana's published model curve (15.4 N at 2.5 mm/s, 200 °C). With his filament pre-heat temperature of 70 °C it beats Bellini on three of Wolff's four materials, but it is 7–23x too high for both PLAs, and the result depends strongly on that pre-heat temperature, which wasn't measured for two of the three printers. Code and results are in [`osswald/`](osswald/).

## Limitations

- 8 materials from 3 labs. The per-lab numbers rest on 2–4 materials each.
- Force curves are digitised from figures.
- Quintana's capillary (L/D = 2.5) is outside every other material's range, so his materials are a geometry extrapolation.
- Bellini assumes the melt is at the heater temperature throughout. The obvious next step would be to correct for the melt being colder than that, but the published heat-transfer coefficients needed for it were themselves fitted to force data, so using them would bring force back into the physics.

## Usage

Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash run_all.sh                  # reuses the saved results in results/full_tuned
bash run_all.sh --fresh          # recompute everything (~45 min)
```

## References

- Bellini, A., Güçeri, S. & Bertoldi, M. (2004). Liquefier dynamics in fused deposition. *Journal of Manufacturing Science and Engineering* 126, 237–246.
- Colón Quintana, J. L., Hiemer, S., Granda Duarte, N. & Osswald, T. (2021). Implementation of shear thinning behavior in the fused filament fabrication melting model: Analytical solution and experimental validation. *Additive Manufacturing* 37, 101687.
- Liu, Z., Mazzei Capote, G. A., Grubis, E., Pandey, A., Blanco Campos, J. C., Hegge, G. R. & Osswald, T. A. (2023). Predicting properties of fused filament fabrication parts through sensors and machine learning. *Journal of Manufacturing and Materials Processing* 7, 186.
- Morley, S. K., Brito, T. V. & Welling, D. T. (2018). Measures of model performance based on the log accuracy ratio. *Space Weather* 16, 69–88.
- Osswald, T. A., Puentes, J. & Kattinger, J. (2018). Fused filament fabrication melting model. *Additive Manufacturing* 22, 51–59.
- Serdeczny, M. P., Comminal, R., Pedersen, D. B. & Spangenberg, J. (2020). Experimental and analytical study of the polymer melt flow through the hot-end in material extrusion additive manufacturing. *Additive Manufacturing* 32, 100997.
- Wolff, R. (2024). *Experimentelle Untersuchungen zum Aufschmelz- und Fließverhalten von Kunststofffilamenten in der FFF und deren Anwendung zur Simulation des Druckprozesses.* Dissertation, Universität Paderborn.

## Acknowledgements

Thanks to my supervisors, Rashid Jamshidi and Hesam Sokhanvari, for their guidance.
