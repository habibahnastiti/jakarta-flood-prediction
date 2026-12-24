"""Re-evaluation of earlier studies' evaluation protocols on our data (secondary analysis).

The models (CNN, LSTM, random forest, logistic regression) and data stay the same; only the protocol changes,
one choice at a time, cumulatively:
  A  strict       ours: temporal split (test 2021-2025), scaling fitted on training data,
                  class weighting, threshold maximising CSI on validation
  B  +random      random day-level 80/20 split (1/8 of the 80% held out for early stopping)
  C  +scale_all   scaling statistics fitted on the whole record before splitting
  D  +no_weights  no class weighting, default threshold 0.5 (accuracy becomes the headline)
  E  +same_day    input window also contains rainfall of the flood day itself (d-5..d+1),
                  which is not available when a next-day forecast is issued
  F  strict+same_day   protocol A with the window of E, to isolate the effect of same-day rain

  python protocol_reeval.py --data /content/drive/MyDrive/flood_cnn
Results go to <data>/results_protocol; finished runs are skipped when restarted.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

import train_flood as tf

PROTOCOLS = {  # split, scaling fitted on, class weighting, threshold rule, same-day rain
    "A_strict":         ("temporal", "train", True,  "csi", False),
    "B_random":         ("random",   "train", True,  "csi", False),
    "C_scale_all":      ("random",   "all",   True,  "csi", False),
    "D_no_weights":     ("random",   "all",   False, "0.5", False),
    "E_same_day":       ("random",   "all",   False, "0.5", True),
    "F_strict_same_day": ("temporal", "train", True,  "csi", True),
}
MODELS = ["cnn", "lstm", "rf", "logreg"]


def windows(folder, D, rain_file):
    """8x8 grids for days d-6..d (as in the main study) and d-5..d+1 (includes the flood day)."""
    z = np.load(folder / rain_file)
    rain = z["rain"][:, tf.ROWS8, tf.COLS8].astype("float32")
    pos = pd.Series(np.arange(len(z["dates"])), index=pd.to_datetime(z["dates"]))
    t = pos[D["dates"]].to_numpy()                       # index of flood day d+1
    shifted = np.stack([rain[i - tf.LAGS + 1:i + 1] for i in t])
    return {False: D["X8"], True: shifted}


def split(D, kind, seed):
    if kind == "temporal":
        return tf.split_indices(D, "temporal", seed)
    p = np.random.default_rng(2000 + seed).permutation(len(D["y"]))
    a, b = int(0.70 * len(p)), int(0.80 * len(p))
    return np.sort(p[:a]), np.sort(p[a:b]), np.sort(p[b:])


def fit_neural(name, X, S, y, tr, va, seed, dev, weighted, max_epochs=200, patience=20):
    tf.set_seed(seed)
    net = (tf.LSTM() if name == "lstm" else tf.CNN()).to(dev)
    X, S, Y = (torch.tensor(a, device=dev) for a in (X, S, y))
    w = (y[tr] == 0).sum() / (y[tr] == 1).sum() if weighted else 1.0
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w, device=dev))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g, tr_t = torch.Generator().manual_seed(seed), torch.tensor(tr)
    best, state, wait, ep = -1.0, None, 0, 0
    for ep in range(1, max_epochs + 1):
        net.train()
        for b in tr_t[torch.randperm(len(tr_t), generator=g)].split(32):
            b = b.to(dev)
            opt.zero_grad()
            loss_fn(net(X[b], S[b]), Y[b]).backward()
            opt.step()
        ap = average_precision_score(y[va], tf.predict(net, X[va], S[va]))
        if ap > best:
            best, wait, state = ap, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    return tf.predict(net, X, S), ep


def run(proto, name, D, W, seed, dev, trees):
    kind, scale_on, weighted, rule, same_day = PROTOCOLS[proto]
    tr, va, te = split(D, kind, seed)
    fit_idx = tr if scale_on == "train" else np.arange(len(D["y"]))
    y, X = D["y"], tf.standardise(W[same_day], fit_idx)
    epochs = None
    cm = (W[same_day] * (tf.CATCHMENT_W / tf.CATCHMENT_W.sum())).sum((2, 3))   # (N, 7) catchment means
    if name == "logreg":   # as in the main study: 7 catchment-mean lags + seasonality
        F = np.concatenate([tf.standardise(cm, fit_idx), D["s"]], 1)
        F = (F - F[fit_idx].mean(0)) / F[fit_idx].std(0)
        m = LogisticRegression(class_weight="balanced" if weighted else None, max_iter=5000)
        p = m.fit(F[tr], y[tr]).predict_proba(F)[:, 1]
    elif name == "rf":
        F = np.concatenate([X.reshape(len(y), -1), tf.standardise(cm, fit_idx)], 1)
        m = RandomForestClassifier(n_estimators=trees, min_samples_leaf=5, max_features="sqrt",
                                   class_weight="balanced_subsample" if weighted else None,
                                   n_jobs=-1, random_state=seed)
        p = m.fit(F[tr], y[tr]).predict_proba(F)[:, 1]
    else:
        p, epochs = fit_neural(name, X, D["s"], y, tr, va, seed, dev, weighted)
    tau = tf.best_csi_threshold(y[va], p[va]) if rule == "csi" else 0.5
    m = tf.metrics(y[te], p[te], tau)
    m.update(accuracy=float(((p[te] >= tau) == (y[te] == 1)).mean()), test_flood_rate=float(y[te].mean()),
             tau=tau, epochs=epochs)
    return p.astype("float32"), m


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path)
    a.add_argument("--rain", default="imerg_early_wib_daily.npz")
    a.add_argument("--seeds", type=int, default=5)
    a.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    a.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    a.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 50 trees, 3 epochs")
    cfg = a.parse_args()
    out = cfg.out or cfg.data / ("results_protocol_quick" if cfg.quick else "results_protocol")
    (out / "runs").mkdir(parents=True, exist_ok=True)
    trees, seeds = (50, 1) if cfg.quick else (500, cfg.seeds)
    if cfg.quick:
        _fit = globals()["fit_neural"]
        globals()["fit_neural"] = lambda *x, **k: _fit(*x, **k, max_epochs=3, patience=2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    D = tf.load_data(cfg.data, cfg.rain)
    W = windows(cfg.data, D, cfg.rain)

    rows = []
    for proto in cfg.protocols:
        for name in cfg.models:
            for seed in range(seeds):
                f = out / "runs" / f"{proto}_{name}_seed{seed}.npz"
                if f.exists():
                    m = np.load(f, allow_pickle=True)["metrics"].item()
                else:
                    t0 = time.time()
                    p, m = run(proto, name, D, W, seed, dev, trees)
                    np.savez(f, p=p, metrics=m)
                    print(f"{proto:18s} {name:5s} seed {seed}: acc {m['accuracy']:.3f}  POD {m['pod']:.2f}  "
                          f"CSI {m['csi']:.3f}  PR-AUC {m['prauc']:.3f}  ROC-AUC {m['rocauc']:.3f}  "
                          f"{time.time() - t0:.0f}s", flush=True)
                rows.append(dict(protocol=proto, model=name, seed=seed, **m))
    r = pd.DataFrame(rows)
    r.to_csv(out / "protocol_runs.csv", index=False)
    cols = ["accuracy", "pod", "far", "csi", "prauc", "rocauc", "test_flood_rate"]
    g = r.groupby(["protocol", "model"], sort=False)[cols]
    t = g.mean().round(3).astype(str) + " ± " + g.std(ddof=1).fillna(0).round(3).astype(str)
    t.to_csv(out / "protocol_summary.csv")
    print("\nTest-set results by protocol, mean ± SD over seeds\n" + t.to_string())
    (out / "protocols.json").write_text(json.dumps(PROTOCOLS, indent=1))
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
