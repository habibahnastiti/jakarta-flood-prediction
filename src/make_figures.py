"""Reproduce Fig. 1-4 of the paper. Run from the repository root, after train_flood.py:

    python src/make_figures.py

Fig. 1  study area: 8x8 grid, mainland Jakarta, land draining through Jakarta, catchment
        weights and the upstream cells masked in the H1 ablation (boundaries from
        data/geo/study_area.geojson, built by src/prepare_geo.py)
Fig. 2  recorded flood days per year, coloured by data split
Fig. 3  precision-recall curves of the seed-averaged models on the 2021-2025 test period
Fig. 4  PR-AUC of the seed-averaged models with 95% block-bootstrap intervals

Only numpy, pandas, matplotlib and scikit-learn are needed (torch is not imported).
PNGs are written to results/figures at 300 dpi.
"""
import ast, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve, average_precision_score

ROOT = Path(".")
DATA, RES, OUT = ROOT / "data", ROOT / "results", ROOT / "results" / "figures"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
STYLE = {   # model: colour, line style, label (Fig. 3)
    "cnn":         ("#257de0", "-",  "CNN"),
    "lstm":        ("#f47230", "--", "LSTM"),
    "rf":          ("#00b894", "-.", "Random forest"),
    "logreg":      ("#f2a600", ":",  "Logistic regression"),
    "persistence": ("#666666", "-",  "Persistence"),
    "climatology": ("#9c9c9c", "--", "Climatology"),
}
NAMES = {"cnn": "CNN", "cnn_masked": "CNN masked", "cnn16": "CNN 16×16", "lstm": "LSTM", "rf": "Random forest",
         "logreg": "Logistic reg.", "persistence": "Persistence", "climatology": "Climatology"}


def constants():
    """LAGS, CATCHMENT_W and UPSTREAM_MASK from train_flood.py, read without importing torch."""
    tree = ast.parse((ROOT / "src" / "train_flood.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.Assign)
            and any(k in ast.unparse(n.targets[0]) for k in ("LAGS", "CATCHMENT_W", "UPSTREAM_MASK"))]
    g = {"np": np}
    exec(compile(ast.Module(keep, []), "train_flood_constants", "exec"), g)
    return g


def targets(lags, rain_file="imerg_early_wib_daily.npz"):
    """Target days d+1 and their labels, chosen as in train_flood.load_data."""
    lab = pd.read_csv(DATA / "jakarta_flood_daily.csv", parse_dates=["date"]).set_index("date")["flood"]
    rdates = set(pd.to_datetime(np.load(DATA / rain_file)["dates"]))
    one, lag = pd.Timedelta(days=1), pd.Timedelta(days=lags)
    t = pd.DatetimeIndex([d for d in lab.index if d - lag in rdates and d - one in rdates and d - one in lab.index])
    return t, lab[t].to_numpy()


def seed_mean(model, n_seeds=5):
    return np.mean([np.load(RES / "runs" / f"temporal_{model}_seed{s}.npz")["p"] for s in range(n_seeds)], 0)


def fig1(C):
    path = DATA / "geo" / "study_area.geojson"
    if not path.exists():
        print(f"Fig. 1 skipped: {path} not found (build it with src/prepare_geo.py)")
        return
    geo = {f["properties"]["name"]: f["geometry"] for f in json.loads(path.read_text(encoding="utf8"))["features"]}

    def draw(ax, g, **kw):
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for p in polys:
            x, y = np.array(p[0]).T
            ax.fill(x, y, **kw)

    plt.rcParams.update({"font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 3.6), dpi=300)
    ax.set_facecolor("#eef3f8")                                         # sea
    draw(ax, geo["land"], fc="#ffffff", ec="#bdbdbd", lw=0.4)
    W, M = C["CATCHMENT_W"], C["UPSTREAM_MASK"]
    for r in range(8):
        for c in range(8):
            lo, la = 106.5 + 0.1 * c, -6.0 - 0.1 * r                    # NW corner of the cell (north-up)
            if W[r, c] > 0:
                ax.add_patch(plt.Rectangle((lo, la - 0.1), 0.1, 0.1, fc="#257de0", alpha=0.08 + 0.42 * W[r, c], lw=0))
            if M[r, c]:
                ax.add_patch(plt.Rectangle((lo, la - 0.1), 0.1, 0.1, fill=False, hatch="////", ec=INK2, lw=0))
    draw(ax, geo["drainage"], fc="none", ec="#257de0", lw=0.9, ls="--")
    draw(ax, geo["jakarta"], fc="none", ec=INK, lw=1.1)
    for k in range(9):                                                  # grid lines
        ax.plot([106.5 + .1 * k] * 2, [-6.8, -6.0], c=INK2, lw=0.35)
        ax.plot([106.5, 107.3], [-6.0 - .1 * k] * 2, c=INK2, lw=0.35)
    bbox = dict(fc="white", ec="none", alpha=0.8, pad=0.6)
    ax.text(106.79, -6.25, "Jakarta", fontsize=7, color=INK, ha="center", bbox=bbox)
    for name, x, y, tx, ty in [("Bogor", 106.80, -6.60, 106.53, -6.56), ("Katulampa", 106.837, -6.633, 106.53, -6.67),
                               ("Puncak", 106.99, -6.70, 107.03, -6.71)]:
        ax.plot(x, y, "o", ms=3, c=INK, zorder=5)
        ax.annotate(name, (x, y), (tx, ty), fontsize=7, color=INK, bbox=bbox,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.text(106.52, -5.93, "Java Sea", fontsize=7, color=INK2, style="italic")
    ax.legend(handles=[Line2D([], [], c=INK, lw=1.1, label="Jakarta (mainland)"),
                       Line2D([], [], c="#257de0", lw=0.9, ls="--", label="Land draining through Jakarta"),
                       mp.Patch(fc="#257de0", alpha=0.35, label="Catchment weight (shade)"),
                       mp.Patch(fill=False, hatch="////", ec=INK2, label="Masked upstream cells (H1)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=6, frameon=False)
    ax.set_xlim(106.35, 107.45); ax.set_ylim(-6.9, -5.88); ax.set_aspect("equal")
    ax.set_xticks([106.5, 106.9, 107.3]); ax.set_yticks([-6.8, -6.4, -6.0])
    ax.set_xticklabels(["106.5°E", "106.9°E", "107.3°E"]); ax.set_yticklabels(["6.8°S", "6.4°S", "6.0°S"])
    for s in ax.spines.values():
        s.set_color(INK2); s.set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.savefig(OUT / "fig1_study_area.png", bbox_inches="tight"); plt.close(fig)
    plt.rcdefaults()


def fig2(dates, y):
    yr = pd.Series(y, index=dates).groupby(dates.year).sum()
    fig, ax = plt.subplots(figsize=(3.4, 2.0), dpi=300)
    ax.bar(yr.index, yr.values, color=["0.6" if a < 2019 else "0.35" if a < 2021 else "tab:blue" for a in yr.index])
    ax.set_ylabel("Flood days", fontsize=7); ax.tick_params(labelsize=6)
    ax.legend(handles=[mp.Patch(color=c, label=l) for c, l in [("0.6", "Training"), ("0.35", "Validation"),
                                                               ("tab:blue", "Test")]], fontsize=6)
    plt.tight_layout(); plt.savefig(OUT / "fig2_flood_days.png"); plt.close(fig)


def fig3(te, y):
    plt.rcParams.update({"font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    yt = y[te]
    for m, (c, ls, label) in STYLE.items():
        p = seed_mean(m)[te]
        pr, rc, _ = precision_recall_curve(yt, p)
        ax.step(rc, pr, where="post", c=c, ls=ls, lw=1.4 if m in ("cnn", "lstm", "rf", "logreg") else 1.0,
                label=f"{label} ({average_precision_score(yt, p):.3f})")
    ax.axhline(yt.mean(), c=INK2, lw=0.6, ls=(0, (1, 2)))
    ax.text(0.99, yt.mean() - 0.006, f"base rate {yt.mean():.3f}", ha="right", va="top", fontsize=6.5, color=INK2)
    ax.set(xlim=(0, 1), ylim=(0, 0.42))
    ax.set_xlabel("Recall (POD)", fontsize=8, color=INK); ax.set_ylabel("Precision", fontsize=8, color=INK)
    ax.grid(c=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=6, loc="upper right", title="PR-AUC", title_fontsize=6, frameon=False)
    ax.set_title("Test period 2021–2025", fontsize=8, loc="left")
    for s in ax.spines.values():
        s.set_color(INK2); s.set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.savefig(OUT / "fig3_pr_curves.png", bbox_inches="tight"); plt.close(fig)
    plt.rcdefaults()


def fig4(y_test):
    bt = pd.read_csv(RES / "bootstrap_prauc_ci.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300)
    k = np.arange(len(bt))
    ax.errorbar(bt.prauc, k, xerr=[bt.prauc - bt.ci_low, bt.ci_high - bt.prauc], fmt="o", ms=3, lw=1, capsize=2)
    ax.set_yticks(k, [NAMES.get(m, m) for m in bt.model]); ax.invert_yaxis()
    ax.axvline(y_test.mean(), c="k", ls="--", lw=.7)
    ax.set_xlabel("PR-AUC with 95% interval", fontsize=7); ax.tick_params(labelsize=6)
    plt.tight_layout(); plt.savefig(OUT / "fig4_prauc_ci.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    C = constants()
    dates, y = targets(C["LAGS"])
    te = np.where(dates.year >= 2021)[0]
    fig1(C)
    fig2(dates, y)
    fig3(te, y)
    fig4(y[te])
    print("figures saved in", OUT)
