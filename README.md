# Next-Day Flood Prediction in Jakarta From Satellite Rainfall Under Temporal Validation

[![Rainfall](https://img.shields.io/badge/Rainfall-GPM%20IMERG%20V07-blue)](https://gpm.nasa.gov/data/imerg)
[![Labels](https://img.shields.io/badge/Labels-BNPB%20DIBI-green)](https://dibi.bnpb.go.id/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

A 2D convolutional neural network (CNN) on daily **GPM IMERG Early Run** rainfall predicts whether **DKI Jakarta floods on the next day**. It is compared with an LSTM, a random forest, logistic regression, persistence and climatology under a **temporal split** (train 2008–2018, validation 2019–2020, test 2021–2025).

> **Authors:** Mirza Azfar Faiz (5003241102), Nur Habibah Putri Nastiti (5003241158)  
> Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia.

## Overview

Each sample is the previous **7 days of 0.1° IMERG rainfall on an 8×8 grid** covering Jakarta and its upstream catchments. The label is 1 if the BNPB disaster database (DIBI) records at least one flood in DKI Jakarta on day d+1. The test period has 70 flood days.

Key experimental components:
- **Split:** by year: train 2008–2018, validation 2019–2020, test 2021–2025. A random 70/15/15 split by day is also run, for comparison only.
- **Seeds:** 5 random seeds (0–4). Results are reported as mean ± SD.
- **Neural nets:** Adam, learning rate 1e-3, batch 32, at most 200 epochs, early stopping patience 20.
- **Random forest:** 500 trees, `min_samples_leaf=5`, `max_features="sqrt"`, `class_weight="balanced_subsample"`.
- **Logistic regression:** balanced class weights, C = 1.
- **Ablations:** `cnn_masked` sets the 7 upstream cells south of Jakarta to the training mean (hypothesis H1). `cnn16` uses a wider 16×16 grid.
- **Uncertainty:** 10,000-sample bootstrap confidence intervals for PR-AUC on the test set.
- **Sensitivity:** the full pipeline is repeated with IMERG **Final Run** rainfall (`results_final/`).

## Results

Temporal split, test 2021–2025. Mean ± SD across 5 seeds (from `results/summary_mean_sd.csv`):

| Model | PR-AUC | ROC-AUC | Brier | POD | FAR | CSI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN (8×8)** | 0.086 ± 0.009 | 0.711 ± 0.017 | 0.205 ± 0.017 | 0.343 ± 0.144 | 0.910 ± 0.018 | 0.073 ± 0.004 |
| CNN, upstream masked | 0.082 ± 0.005 | 0.692 ± 0.021 | 0.216 ± 0.031 | 0.217 ± 0.099 | 0.904 ± 0.024 | 0.066 ± 0.005 |
| CNN (16×16) | 0.079 ± 0.016 | 0.693 ± 0.042 | 0.219 ± 0.013 | 0.217 ± 0.188 | 0.910 ± 0.051 | 0.049 ± 0.034 |
| LSTM | 0.084 ± 0.008 | 0.717 ± 0.013 | 0.146 ± 0.038 | 0.203 ± 0.163 | 0.918 ± 0.048 | 0.058 ± 0.033 |
| Random forest | 0.075 ± 0.002 | 0.704 ± 0.011 | 0.039 ± 0.000 | 0.574 ± 0.056 | 0.932 ± 0.006 | 0.065 ± 0.006 |
| Logistic regression* | 0.088 | 0.726 | 0.212 | 0.243 | 0.915 | 0.067 |
| Persistence* | 0.061 | 0.569 | 0.064 | 0.171 | 0.829 | 0.094 |
| Climatology* | 0.063 | 0.631 | 0.037 | 0.200 | 0.901 | 0.071 |

\* Deterministic, so there is no SD across seeds. A test-set flood day occurs about once every 26 days, so PR-AUC is low for every model.

**Bootstrap test (5-seed ensemble, PR-AUC difference CNN minus model, 95% CI; from `results/bootstrap_prauc_ci.csv`):**
- **H1, CNN vs. upstream masked:** +0.011 [−0.007, 0.027]. The interval includes zero, so H1 is not supported.
- **CNN vs. persistence:** +0.035 [−0.007, 0.094]; **vs. climatology:** +0.034 [−0.009, 0.090].
- No difference between the CNN and any other model has a 95% interval that excludes zero.

## Installation

```bash
git clone https://github.com/habibahnastiti/jakarta-flood-prediction.git
cd jakarta-flood-prediction
pip install -r requirements.txt
```

Python 3.13. A GPU is recommended. We used an NVIDIA Tesla T4 on Google Colab; total training time was about **5-10 minutes**.

## Data

The processed inputs are in `data/`:
- `imerg_early_wib_daily.npz`, `imerg_final_wib_daily.npz`: daily IMERG rainfall (mm/day, WIB days), 16×16 grid
- `jakarta_flood_daily.csv`: one row per day with a flood flag (0/1) and the affected city codes in DKI Jakarta, from DIBI
- `geo/study_area.geojson`: boundaries for Fig. 1 (rebuild with `src/prepare_geo.py`, needs `pip install shapely pyshp`)

## Reproducing the Paper

Run from the repository root:

```bash
python src/train_flood.py --data data --out results                  # Tables IV, V (+ random split)
python src/train_flood.py --data data --out results_final \
       --rain imerg_final_wib_daily.npz --splits temporal            # Final Run sensitivity
python src/protocol_reeval.py --data data --out results_protocol     # Table VI
python src/secondary_analyses.py                                     # Sections IV-D and IV-E
python src/make_figures.py                                           # Figs. 1–4 (no GPU needed)
```

Table VII is taken from `results/test_flood_days_detected.csv`, the saved probabilities in `results/runs/` and the rainfall data. Experiment settings are listed in `configs/settings.md`.

## Figures

Saved in `results/figures/`: study area map, flood days per year, precision–recall curves, and PR-AUC with bootstrap confidence intervals.

## Data Sources

- **Rainfall:** NASA GPM IMERG V07 Early and Final Run, https://gpm.nasa.gov/data/imerg
- **Flood records:** BNPB DIBI, https://dibi.bnpb.go.id/ (accessed 21 December 2026)
- **Boundaries and catchment weights:** OpenStreetMap (© OpenStreetMap contributors, ODbL 1.0) and HydroBASINS level 12 (Lehner & Grill 2013, CC BY 4.0), https://www.hydrosheds.org

## Citation

```bibtex
@misc{2026jakartaflood,
  title={Next-Day Flood Prediction in Jakarta From Satellite Rainfall Under Temporal Validation},
  author={Faiz, Mirza Azfar and Nastiti, Nur Habibah Putri},
  year={2026},
  note={Department of Statistics, Institut Teknologi Sepuluh Nopember}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The data keep the terms of their providers (NASA GPM, BNPB, OpenStreetMap ODbL, HydroBASINS CC BY 4.0).
