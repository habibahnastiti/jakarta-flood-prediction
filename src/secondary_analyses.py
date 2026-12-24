"""Secondary analyses reported in Sections IV-D, IV-E and V of the paper.

Uses only files written by train_flood.py; nothing is re-trained, and torch is not needed.

  IV-D  Early vs Final Run on the same test days: seed-averaged PR-AUC of the models trained on
        each run, scored on the 1,735 test days both runs cover, with a 95% block-bootstrap
        interval (calendar months, 10,000 replicates) for the Final-minus-Early difference.
  IV-E  Rain on the issue day vs the flood day: catchment-mean rainfall as a score on its own,
        the share of test floods with more rain on the flood day, and the floods missed by all
        six learned models.

Run from the repository root, after train_flood.py has filled results/ and results_final/:

    python src/secondary_analyses.py
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as prauc, roc_auc_score as rocauc

ROOT = Path(".")
DATA, RES_E, RES_F = ROOT / "data", ROOT / "results", ROOT / "results_final"
LEARNED = ["cnn", "cnn_masked", "cnn16", "lstm", "rf", "logreg"]
COMPARED = {"cnn": "CNN", "lstm": "LSTM", "rf": "Random forest", "logreg": "Logistic regression"}
SEEDS, REPS = 5, 10000


def constants():
    """LAGS, ROWS8, COLS8 and CATCHMENT_W from train_flood.py, read without importing torch."""
    tree = ast.parse((ROOT / "src" / "train_flood.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.Assign)
            and any(k in ast.unparse(n.targets[0]) for k in ("LAGS", "ROWS8", "CATCHMENT_W"))]
    g = {"np": np}
    exec(compile(ast.Module(keep, []), "train_flood_constants", "exec"), g)
    return g


C = constants()
W = C["CATCHMENT_W"] / C["CATCHMENT_W"].sum()
LABELS = pd.read_csv(DATA / "jakarta_flood_daily.csv", parse_dates=["date"]).set_index("date")["flood"]


def load(rain_file):
    """Target days (d+1), labels and daily catchment-mean rain, built as in train_flood.load_data."""
    z = np.load(DATA / rain_file)
    dates = pd.to_datetime(z["dates"])
    pos = pd.Series(np.arange(len(dates)), index=dates)
    one, lags = pd.Timedelta(days=1), pd.Timedelta(days=C["LAGS"])
    targets = pd.DatetimeIndex([t for t in LABELS.index
                                if t - lags in pos.index and t - one in pos.index and t - one in LABELS.index])
    cm = pd.Series((z["rain"][:, C["ROWS8"], C["COLS8"]] * W).sum((1, 2)), index=dates)
    return dict(dates=targets, y=LABELS[targets].to_numpy(), cm=cm)


def seed_mean(folder, model):
    return np.mean([np.load(folder / "runs" / f"temporal_{model}_seed{s}.npz")["p"] for s in range(SEEDS)], 0)


def month_draws(days, y, reps=REPS, seed=0):
    """Block-bootstrap resamples of calendar months (as in train_flood.block_bootstrap)."""
    months = days.to_period("M")
    groups = [np.where(months == m)[0] for m in months.unique()]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(reps)]
    return [d for d in draws if y[d].sum() > 0]


def early_vs_final():
    E, F = load("imerg_early_wib_daily.npz"), load("imerg_final_wib_daily.npz")
    f_te = np.where(F["dates"].year >= 2021)[0]
    days = F["dates"][f_te]
    e_pos = pd.Series(np.arange(len(E["dates"])), index=E["dates"])[days].to_numpy()
    y = F["y"][f_te]
    assert (E["y"][e_pos] == y).all()
    draws = month_draws(days, y)
    print(f"IV-D  Early vs Final Run on the same {len(days):,} test days "
          f"({days.min():%d %b %Y} to {days.max():%d %b %Y}, {int(y.sum())} flood days)")
    print(f"      {'model':20s} {'Early':>6s} {'Final':>6s} {'Final-Early':>12s}  95% CI")
    for m, name in COMPARED.items():
        pe, pf = seed_mean(RES_E, m)[e_pos], seed_mean(RES_F, m)[f_te]
        diff = np.array([prauc(y[i], pf[i]) - prauc(y[i], pe[i]) for i in draws])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f"      {name:20s} {prauc(y, pe):6.3f} {prauc(y, pf):6.3f} {prauc(y, pf) - prauc(y, pe):+12.3f}"
              f"  [{lo:+.3f}, {hi:+.3f}]")


def rain_diagnostics():
    E = load("imerg_early_wib_daily.npz")
    te = np.where(E["dates"].year >= 2021)[0]
    days, y = E["dates"][te], E["y"][te]
    issue = E["cm"][days - pd.Timedelta(days=1)].to_numpy()      # day d: known when the forecast is issued
    flood = E["cm"][days].to_numpy()                             # day d+1: not yet known
    print(f"\nIV-E  Catchment-mean rain as a score on its own ({len(days):,} test days, base rate {y.mean():.3f})")
    print(f"      issue-day rain : PR-AUC {prauc(y, issue):.3f}  ROC-AUC {rocauc(y, issue):.3f}")
    print(f"      flood-day rain : PR-AUC {prauc(y, flood):.3f}  ROC-AUC {rocauc(y, flood):.3f}")

    det = pd.read_csv(RES_E / "test_flood_days_detected.csv", parse_dates=["date"])
    det["flood_day_rain"] = E["cm"][det.date].to_numpy()
    more = (det.flood_day_rain > det.catchment_rain_day_d_mm).mean()
    missed = det[det[LEARNED].sum(axis=1) == 0]
    print(f"      test floods with more rain on the flood day than on the issue day: {more:.0%} of {len(det)}")
    print(f"      floods missed by all six learned models: {len(missed)} "
          f"(median issue-day rain {missed.catchment_rain_day_d_mm.median():.1f} mm)")
    for k, g in det.groupby("cnn"):
        print(f"      CNN {['missed', 'detected'][k]:8s}: {len(g):2d} floods, "
              f"median issue-day rain {g.catchment_rain_day_d_mm.median():.1f} mm")


if __name__ == "__main__":
    early_vs_final()
    rain_diagnostics()
