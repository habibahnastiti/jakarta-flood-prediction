"""Next-day Jakarta flood prediction: 2D CNN on IMERG grids vs. comparison models.

Implements Section III of the paper:
  inputs   7 daily WIB rainfall grids (days d-6..d), label = DIBI flood on day d+1
  split    temporal: train 2008-2018, val 2019-2020, test 2021-2025 (by year of day d+1)
           secondary: random day-level 70/15/15
  models   cnn, cnn_masked (H1), cnn16 (16x16 grid), lstm, rf, logreg, persistence, climatology
  metrics  PR-AUC (primary), ROC-AUC, Brier, POD, FAR, CSI at a threshold maximising CSI on val
  CIs      block bootstrap of test calendar months (temporal split)

Each finished run is saved under <out>/runs, so an interrupted run continues where it stopped.

  python train_flood.py --data /content/drive/MyDrive/flood_cnn                 # full experiment
  python train_flood.py --data /content/drive/MyDrive/flood_cnn --quick         # 2-minute smoke test
  python train_flood.py --data ... --rain imerg_final_wib_daily.npz --splits temporal --out .../results_final
"""
import argparse, json, os, platform, sys, time, warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # needed for deterministic CUDA
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

# ---------------------------------------------------------------- fixed before training
TRAIN_YEARS, VAL_YEARS, TEST_YEARS = range(2008, 2019), range(2019, 2021), range(2021, 2026)
LAGS = 7
ROWS8, COLS8 = slice(3, 11), slice(4, 12)   # 8x8 study grid in the 16x16 download:
                                            # cell centres 6.05-6.75 S, 106.55-107.25 E (north-up)
# Share of each 8x8 cell (0-1) lying in mainland Jakarta or land draining through it
# (OpenStreetMap city boundaries + HydroBASINS level 12). Used for catchment-mean rainfall.
CATCHMENT_W = np.array([
    [0.0, 0.423, 0.154, 0.018, 0.087, 0.044, 0.0, 0.0],
    [0.0, 0.553, 0.995, 0.911, 1.0, 0.239, 0.0, 0.0],
    [0.0, 0.448, 1.0, 1.0, 0.739, 0.012, 0.0, 0.0],
    [0.0, 0.074, 0.952, 1.0, 0.373, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.717, 0.683, 0.003, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.31, 0.341, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.002, 0.369, 0.593, 0.003, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.436, 0.0, 0.0, 0.0]])
# H1 mask: the 7 cells south of Jakarta's boundary whose land drains into the city.
UPSTREAM_MASK = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0]], dtype=bool)
MODELS = ["cnn", "cnn_masked", "cnn16", "lstm", "rf", "logreg", "persistence", "climatology"]
NEURAL = {"cnn", "cnn_masked", "cnn16", "lstm"}


# ---------------------------------------------------------------- data
def load_data(folder, rain_file="imerg_early_wib_daily.npz"):
    z = np.load(folder / rain_file)
    rain = z["rain"].astype("float32")                      # (days, 16, 16) mm/day, north-up
    rdates = pd.to_datetime(z["dates"])
    lab = pd.read_csv(folder / "jakarta_flood_daily.csv", parse_dates=["date"]).set_index("date")["flood"]
    if np.isnan(rain).any():
        sys.exit("rainfall file has missing values; rebuild it")
    pos = pd.Series(np.arange(len(rdates)), index=rdates)
    # target day t = d+1; needs rain for d-6..d and the label of day d (persistence)
    targets = [t for t in lab.index
               if (t - pd.Timedelta(days=LAGS)) in pos.index and (t - pd.Timedelta(days=1)) in pos.index
               and (t - pd.Timedelta(days=1)) in lab.index]
    targets = pd.DatetimeIndex(targets)
    d_idx = pos[targets - pd.Timedelta(days=1)].to_numpy()
    X16 = np.stack([rain[i - LAGS + 1:i + 1] for i in d_idx])            # (N, 7, 16, 16)
    y = lab[targets].to_numpy().astype("float32")
    y_prev = lab[targets - pd.Timedelta(days=1)].to_numpy().astype("float32")
    doy = (targets - pd.Timedelta(days=1)).dayofyear.to_numpy()    # n_d: day of year of issue day d
    s = np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1).astype("float32")
    X8 = X16[:, :, ROWS8, COLS8]
    w = CATCHMENT_W / CATCHMENT_W.sum()
    cm = (X8 * w).sum((2, 3))                                            # (N, 7) catchment-mean mm/day
    return dict(dates=targets, y=y, y_prev=y_prev, s=s, X8=X8, X16=X16, cm=cm,
                month=targets.month.to_numpy())


def split_indices(D, kind, seed):
    n = len(D["y"])
    if kind == "temporal":
        yr = D["dates"].year
        return tuple(np.where(np.isin(yr, list(r)))[0] for r in (TRAIN_YEARS, VAL_YEARS, TEST_YEARS))
    p = np.random.default_rng(1000 + seed).permutation(n)
    a, b = int(0.70 * n), int(0.85 * n)
    return np.sort(p[:a]), np.sort(p[a:b]), np.sort(p[b:])


def standardise(a, tr):
    """log(1+R), then (x - mu) / sigma with mu, sigma from the training samples only (Eq. 4)."""
    a = np.log1p(a)
    mu, sd = a[tr].mean(), a[tr].std()
    return ((a - mu) / sd).astype("float32")


# ---------------------------------------------------------------- neural models
class Head(nn.Module):
    """[z; s_d] -> dropout -> Dense 32 ReLU -> Dense 1 (Eq. 7, logits)."""
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.3), nn.Linear(n_in + 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, z, s):
        return self.net(torch.cat([z, s], 1)).squeeze(1)


def conv(cin, cout):
    return [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU()]


class CNN(nn.Module):
    """Table II. big=True (16x16 grid) adds one conv-pool block in front."""
    def __init__(self, big=False):
        super().__init__()
        front = conv(LAGS, 32) + [nn.MaxPool2d(2)] + conv(32, 32) if big else conv(LAGS, 32)
        self.features = nn.Sequential(*front, *conv(32, 32), nn.MaxPool2d(2), *conv(32, 64),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = Head(64)

    def forward(self, x, s):
        return self.head(self.features(x), s)


class LSTM(nn.Module):
    """Seven flattened 64-cell grids, 64 hidden units, same head as the CNN."""
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.head = Head(64)

    def forward(self, x, s):
        _, (h, _) = self.lstm(x.flatten(2))
        return self.head(h[-1], s)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.use_deterministic_algorithms(True, warn_only=True)
    warnings.filterwarnings("ignore", message=".*does not have a deterministic implementation.*")


def predict(net, X, S, bs=1024):
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(X[i:i + bs], S[i:i + bs])) for i in range(0, len(X), bs)]).cpu().numpy()


def train_neural(name, X, S, y, tr, va, seed, dev, max_epochs, patience):
    set_seed(seed)
    net = (CNN(big=True) if name == "cnn16" else LSTM() if name == "lstm" else CNN()).to(dev)
    X, S = torch.tensor(X, device=dev), torch.tensor(S, device=dev)
    Y = torch.tensor(y, device=dev)
    pos_w = torch.tensor((y[tr] == 0).sum() / (y[tr] == 1).sum(), device=dev)   # w+ = N-/N+ (Eq. 9)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    tr_t = torch.tensor(tr)
    best, best_state, wait, ep = -1.0, None, 0, 0
    for ep in range(1, max_epochs + 1):
        net.train()
        for b in tr_t[torch.randperm(len(tr_t), generator=g)].split(32):
            b = b.to(dev)
            opt.zero_grad()
            loss_fn(net(X[b], S[b]), Y[b]).backward()
            opt.step()
        ap = average_precision_score(y[va], predict(net, X[va], S[va]))
        if ap > best:
            best, wait = ap, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    return predict(net, X, S), dict(epochs=ep, best_val_prauc=best,
                                    params=sum(p.numel() for p in net.parameters()))


# ---------------------------------------------------------------- one run = one model, split, seed
def run_model(name, D, kind, seed, dev, cfg):
    tr, va, te = split_indices(D, kind, seed)
    y = D["y"]
    info = {}
    if name in NEURAL:
        X = standardise(D["X16"] if name == "cnn16" else D["X8"], tr)
        if name == "cnn_masked":
            X = X * ~UPSTREAM_MASK                   # Eq. 8: masked cells = training mean (0)
        p, info = train_neural(name, X, D["s"], y, tr, va, seed, dev, cfg.max_epochs, cfg.patience)
    elif name == "rf":
        F = np.concatenate([standardise(D["X8"], tr).reshape(len(y), -1), standardise(D["cm"], tr)], 1)
        m = RandomForestClassifier(n_estimators=cfg.trees, min_samples_leaf=5, max_features="sqrt",
                                   class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        p = m.fit(F[tr], y[tr]).predict_proba(F)[:, 1]
        info = dict(features=F.shape[1])
    elif name == "logreg":
        F = np.concatenate([standardise(D["cm"], tr), D["s"]], 1)
        F = (F - F[tr].mean(0)) / F[tr].std(0)
        p = LogisticRegression(class_weight="balanced", max_iter=5000).fit(F[tr], y[tr]).predict_proba(F)[:, 1]
    elif name == "persistence":
        p = D["y_prev"].copy()
    elif name == "climatology":
        freq = pd.Series(y[tr]).groupby(D["month"][tr]).mean()
        p = freq.reindex(D["month"]).fillna(y[tr].mean()).to_numpy()
    # persistence is a yes/no rule (flood tomorrow if a flood today); every other model gets the CSI threshold
    tau = 0.5 if name == "persistence" else best_csi_threshold(y[va], p[va])
    return dict(p=p.astype("float32"), tr=tr, va=va, te=te, tau=tau, info=info,
                metrics=metrics(y[te], p[te], tau))


# ---------------------------------------------------------------- metrics
def best_csi_threshold(y, p):
    """Threshold tau (predict flood if p >= tau) that maximises CSI on these samples."""
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    last = np.r_[ps[1:] != ps[:-1], True]           # only cut between distinct values
    csi = tp / (tp + fp + (ys.sum() - tp))
    csi = np.where(last, csi, -1)
    return float(ps[int(np.argmax(csi))])


def metrics(y, p, tau):
    hit = p >= tau
    tp, fp, fn = int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum()), int((~hit & (y == 1)).sum())
    nan = float("nan")
    return dict(prauc=average_precision_score(y, p), rocauc=roc_auc_score(y, p),
                brier=float(np.mean((p - y) ** 2)),
                pod=tp / (tp + fn) if tp + fn else nan, far=fp / (tp + fp) if tp + fp else nan,
                csi=tp / (tp + fp + fn) if tp + fp + fn else nan, tp=tp, fp=fp, fn=fn)


def block_bootstrap(D, te, probs, reps, seed=0):
    """95% CIs by resampling test calendar months; returns PR-AUC per model and CNN-minus-model differences."""
    months = D["dates"][te].to_period("M")
    groups = [np.where(months == m)[0] for m in months.unique()]
    y = D["y"][te]
    rng = np.random.default_rng(seed)
    names = list(probs)
    out = np.full((reps, len(names)), np.nan)
    for r in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].sum() == 0:
            continue
        out[r] = [average_precision_score(y[idx], probs[n][te][idx]) for n in names]
    rows = []
    for j, n in enumerate(names):
        a = out[:, j]
        rows.append(dict(model=n, prauc=average_precision_score(y, probs[n][te]),
                         ci_low=np.nanpercentile(a, 2.5), ci_high=np.nanpercentile(a, 97.5)))
        if "cnn" in names and n != "cnn":
            dlt = out[:, names.index("cnn")] - a
            rows[-1].update(delta_cnn_minus_model=average_precision_score(y, probs["cnn"][te]) - rows[-1]["prauc"],
                            delta_ci_low=np.nanpercentile(dlt, 2.5), delta_ci_high=np.nanpercentile(dlt, 97.5),
                            share_cnn_better=float(np.nanmean(dlt > 0)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder with the .npz and .csv")
    ap.add_argument("--out", type=Path, help="results folder (default: <data>/results)")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--splits", nargs="+", default=["temporal", "random"], choices=["temporal", "random"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rain", default="imerg_early_wib_daily.npz",
                    help="rainfall file in --data (imerg_final_wib_daily.npz for the Final Run check)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 seeds, 3 epochs, 50 trees, 200 bootstrap reps")
    cfg = ap.parse_args()
    cfg.max_epochs, cfg.patience, cfg.trees, cfg.reps = 200, 20, 500, 10000
    if cfg.quick:
        cfg.seeds, cfg.max_epochs, cfg.patience, cfg.trees, cfg.reps = 2, 3, 2, 50, 200
    out = cfg.out or cfg.data / ("results_quick" if cfg.quick else "results")
    (out / "runs").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = dict(rain_file=cfg.rain, python=platform.python_version(), torch=torch.__version__, sklearn=sklearn.__version__,
               numpy=np.__version__, pandas=pd.__version__, device=str(dev),
               gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None, platform=platform.platform(),
               config=dict(max_epochs=cfg.max_epochs, patience=cfg.patience, trees=cfg.trees,
                           bootstrap_reps=cfg.reps, seeds=cfg.seeds, quick=cfg.quick))
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    print(json.dumps(env, indent=2))

    D = load_data(cfg.data, cfg.rain)
    for kind in cfg.splits:
        tr, va, te = split_indices(D, kind, 0)
        print(f"{kind} split: " + ", ".join(f"{n} {len(i)} days / {int(D['y'][i].sum())} floods"
                                            for n, i in zip(("train", "val", "test"), (tr, va, te))))

    rows = []
    for kind in cfg.splits:
        for name in cfg.models:
            for seed in range(cfg.seeds):
                f = out / "runs" / f"{kind}_{name}_seed{seed}.npz"
                if f.exists():
                    r = np.load(f, allow_pickle=True)
                    res = dict(p=r["p"], tau=float(r["tau"]), metrics=r["metrics"].item(), info=r["info"].item())
                else:
                    t0 = time.time()
                    res = run_model(name, D, kind, seed, dev, cfg)
                    np.savez(f, p=res["p"], tau=res["tau"], metrics=res["metrics"], info=res["info"])
                    m = res["metrics"]
                    print(f"{kind:8s} {name:12s} seed {seed}: PR-AUC {m['prauc']:.3f}  ROC-AUC {m['rocauc']:.3f}  "
                          f"CSI {m['csi']:.3f}  {res['info']}  {time.time() - t0:.0f}s", flush=True)
                rows.append(dict(split=kind, model=name, seed=seed, tau=res["tau"], **res["metrics"], **res["info"]))

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "all_runs.csv", index=False)
    cols = ["prauc", "rocauc", "brier", "pod", "far", "csi"]
    g = runs.groupby(["split", "model"], sort=False)[cols]
    summary = g.mean().round(3).astype(str) + " ± " + g.std(ddof=1).fillna(0).round(3).astype(str)
    summary.to_csv(out / "summary_mean_sd.csv")
    print("\nTest-set results, mean ± SD over seeds\n" + summary.to_string())

    if "temporal" in cfg.splits:
        tr, va, te = split_indices(D, "temporal", 0)
        y = D["y"]
        ens, ens_rows = {}, []
        for name in cfg.models:
            ps = [np.load(out / "runs" / f"temporal_{name}_seed{s}.npz")["p"] for s in range(cfg.seeds)]
            ens[name] = np.mean(ps, 0)
            tau = 0.5 if name == "persistence" else best_csi_threshold(y[va], ens[name][va])
            ens_rows.append(dict(model=name, tau=tau, **metrics(y[te], ens[name][te], tau)))
        pd.DataFrame(ens_rows).to_csv(out / "ensemble_test_metrics.csv", index=False)
        boot = block_bootstrap(D, te, ens, cfg.reps)
        boot.to_csv(out / "bootstrap_prauc_ci.csv", index=False)
        print("\nSeed-averaged models, test PR-AUC with 95% block-bootstrap CIs\n" + boot.round(3).to_string(index=False))
        if {"cnn", "cnn_masked"} <= set(cfg.models):
            b = boot.set_index("model").loc["cnn_masked"]
            print(f"\nH1 (CNN full minus masked): dPR-AUC {b.delta_cnn_minus_model:.3f}, "
                  f"95% CI [{b.delta_ci_low:.3f}, {b.delta_ci_high:.3f}] -> "
                  + ("supported" if b.delta_ci_low > 0 else "not supported"))
        # every test flood day with the models that caught it (seed-averaged probability >= its tau)
        taus = {r["model"]: r["tau"] for r in ens_rows}
        fd = te[y[te] == 1]
        det = pd.DataFrame({"date": D["dates"][fd].strftime("%Y-%m-%d"),
                            "catchment_rain_day_d_mm": D["cm"][fd, -1].round(1),
                            "catchment_rain_7d_mm": D["cm"][fd].sum(1).round(1),
                            **{n: (ens[n][fd] >= taus[n]).astype(int) for n in cfg.models}})
        det.to_csv(out / "test_flood_days_detected.csv", index=False)
        print(f"\nDetected test flood days (of {len(fd)}): "
              + ", ".join(f"{n} {det[n].sum()}" for n in cfg.models))
    print(f"\nAll results saved in {out}")


if __name__ == "__main__":
    main()
