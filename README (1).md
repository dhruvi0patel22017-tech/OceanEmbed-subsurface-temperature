# OceanEmbed: Subsurface Ocean Temperature Reconstruction from Surface Data

A deep learning pipeline that reconstructs ocean temperature at 15 depth levels (0-1000 m) from
daily surface observations (SST, SSS, SSH, surface currents, surface winds), using a U-Net
(CNN encoder-decoder with skip connections). Built around the North Indian Ocean problem
(5-30N, 45-105E).

## What it does
1. Loads a CSV (one row per day x grid point) and converts it to gridded arrays
2. Chronological train/val/test split, normalisation from training data only (no leakage)
3. Trains a U-Net with a land-masked MSE loss
4. Reports RMSE, correlation, bias and R2 **per depth**
5. Estimates prediction uncertainty with Monte Carlo Dropout
6. Computes Tropical Cyclone Heat Potential (TCHP) and the 26C isotherm depth from predicted profiles

## Run
```bash
pip install -r requirements.txt
python ocean_single.py
```
If `ocean_data.csv` is missing, a synthetic demo dataset is generated automatically.
Outputs are saved in `results/` (`summary.png`, `metrics_per_depth.csv`).

## Using your own data
Provide `ocean_data.csv` with columns:
`date, lat, lon, sst, sss, ssh, u_cur, v_cur, u_wind, v_wind, t_0, t_5, t_10, t_20, t_30, t_50, t_75, t_100, t_125, t_150, t_200, t_300, t_500, t_700, t_1000`
(land points can simply be left out). Real sources: Copernicus Marine (GLORYS reanalysis for the
target, satellite products for inputs), CCMP winds, gridded ARGO for validation.

## Important note on results
The bundled demo data is **synthetic**: deep temperature is generated from surface variables by
formula, so the demo scores are far better than a real ocean would give. It only demonstrates that
the pipeline runs end to end. Real-data results (especially at 500-1000 m, where the surface signal
is weak) must be evaluated separately, ideally against independent ARGO profiles.

## Roadmap
- Train and validate on real GLORYS + satellite data and gridded ARGO
- Explainability (which surface variable drives each depth)
- Robustness to missing inputs
- Two-stage training: GLORYS pretraining, ARGO fine-tuning
