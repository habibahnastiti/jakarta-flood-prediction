"""Figures for the paper (300-dpi PNG, sized for one IEEE column = 3.5 in).

  py make_figures.py --root <project folder> --rain <imerg_early_wib_daily.npz> --geo <geo folder>

Fig. 1  study area: 8x8 grid, Jakarta, land draining through Jakarta (HydroBASINS lev. 12),
        the 7 upstream cells masked in the ablation, catchment weights
Fig. 2  (a) precision-recall curves on the 2021-2025 test period (seed-averaged probabilities)
        (b) test PR-AUC under the six evaluation protocols
Fig. 3  rainfall on the issue day vs the flood day for every test flood, by CNN detection
"""
import argparse, ast, glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

# reference categorical slots 1-4 (fixed order, one model per hue) + neutral greys for baselines
STYLE = {
    "cnn":         dict(c="#257de0", ls="-",  m="o", label="CNN"),
    "lstm":        dict(c="#f47230", ls="--", m="s", label="LSTM"),
    "rf":          dict(c="#00b894", ls="-.", m="^", label="Random forest"),
    "logreg":      dict(c="#f2a600", ls=":",  m="D", label="Logistic regression"),
    "persistence": dict(c="#666666", ls="-",  m="v", label="Persistence"),
    "climatology": dict(c="#9c9c9c", ls="--", m="x", label="Climatology"),
}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def study_constants(root):
    """CATCHMENT_W, UPSTREAM_MASK, ROWS8, COLS8 from train_flood.py without importing torch."""
    tree = ast.parse((root / "colab" / "train_flood.py").read_text(encoding="utf8"))
    g = {"np": np}
    keep = [n for n in tree.body if isinstance(n, ast.Assign)
            and any(k in ast.unparse(n.targets[0]) for k in ("CATCHMENT_W", "UPSTREAM_MASK", "ROWS8"))]
    exec(compile(ast.Module(keep, []), "c", "exec"), g)
    return g


def targets(root):
    lab = pd.read_csv(root / "data" / "labels" / "jakarta_flood_daily.csv", parse_dates=["date"]).set_index("date")["flood"]
    d = lab.index[lab.index >= pd.Timestamp("2008-01-02")]
    assert len(d) == 6574
    te = np.where(d.year >= 2021)[0]
    return d, te, lab[d].to_numpy()[te]


def seed_mean(folder, prefix, model, te):
    return np.mean([np.load(folder / f"{prefix}_{model}_seed{s}.npz")["p"] for s in range(5)], 0)[te]


def fig1(root, geo, C, out):
    sys.path.insert(0, str(geo / "lib"))
    import shapefile
    from shapely.geometry import shape, box
    from shapely.ops import unary_union
    shp = glob.glob(str(geo / "b12" / "**" / "*.shp"), recursive=True)[0]
    B = [(s.record.as_dict(), shape(s.shape.__geo_interface__).buffer(0))
         for s in shapefile.Reader(shp).iterShapeRecords(bbox=[105.9, -7.6, 107.9, -5.7])]
    land = unary_union([g for _, g in B])
    jak = unary_union([shape(json.load(open(f))[0]["geojson"]).buffer(0)
                       for f in glob.glob(str(geo / "city_*.json"))]).intersection(land)
    by = {d["HYBAS_ID"]: g for d, g in B}
    up = {}
    for d, g in B:
        up.setdefault(d["NEXT_DOWN"], []).append(d["HYBAS_ID"])
    S, q = set(), [d["HYBAS_ID"] for d, g in B if g.intersection(jak).area > .05 * g.area]
    while q:
        i = q.pop()
        if i not in S:
            S.add(i); q += up.get(i, [])
    drain = unary_union([by[i] for i in S]).union(jak)

    def draw(ax, geom, **kw):
        for p in getattr(geom, "geoms", [geom]):
            if p.geom_type == "Polygon":
                ax.fill(*p.exterior.xy, **kw)

    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    ax.set_facecolor("#eef3f8")                                   # sea
    draw(ax, land, fc="#ffffff", ec="#bdbdbd", lw=0.4)
    W = C["CATCHMENT_W"]; M = C["UPSTREAM_MASK"]
    for r in range(8):
        for c in range(8):
            lo, la = 106.5 + 0.1 * c, -6.0 - 0.1 * r              # NW corner of the cell (north-up)
            if W[r, c] > 0:
                ax.add_patch(plt.Rectangle((lo, la - 0.1), 0.1, 0.1, fc="#257de0", alpha=0.08 + 0.42 * W[r, c], lw=0))
            if M[r, c]:
                ax.add_patch(plt.Rectangle((lo, la - 0.1), 0.1, 0.1, fill=False, hatch="////", ec=INK2, lw=0))
    draw(ax, drain, fc="none", ec="#257de0", lw=0.9, ls="--")
    draw(ax, jak, fc="none", ec=INK, lw=1.1)
    for k in range(9):                                            # grid lines
        ax.plot([106.5 + .1 * k] * 2, [-6.8, -6.0], c=INK2, lw=0.35)
        ax.plot([106.5, 107.3], [-6.0 - .1 * k] * 2, c=INK2, lw=0.35)
    box_ = dict(fc="white", ec="none", alpha=0.8, pad=0.6)
    ax.text(106.79, -6.25, "Jakarta", fontsize=7, color=INK, ha="center", bbox=box_)
    for name, x, y, tx, ty in [("Bogor", 106.80, -6.60, 106.53, -6.56), ("Katulampa", 106.837, -6.633, 106.53, -6.67),
                               ("Puncak", 106.99, -6.70, 107.03, -6.71)]:
        ax.plot(x, y, "o", ms=3, c=INK, zorder=5)
        ax.annotate(name, (x, y), (tx, ty), fontsize=7, color=INK, bbox=box_,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.text(106.52, -5.93, "Java Sea", fontsize=7, color=INK2, style="italic")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], c=INK, lw=1.1, label="Jakarta (mainland)"),
                       Line2D([], [], c="#257de0", lw=0.9, ls="--", label="Land draining through Jakarta"),
                       Patch(fc="#257de0", alpha=0.35, label="Catchment weight (shade)"),
                       Patch(fill=False, hatch="////", ec=INK2, label="Masked upstream cells (H1)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=6, frameon=False)
    ax.set_xlim(106.35, 107.45); ax.set_ylim(-6.9, -5.88); ax.set_aspect("equal")
    ax.set_xticks([106.5, 106.9, 107.3]); ax.set_yticks([-6.8, -6.4, -6.0])
    ax.set_xticklabels(["106.5°E", "106.9°E", "107.3°E"]); ax.set_yticklabels(["6.8°S", "6.4°S", "6.0°S"])
    fig.savefig(out / "fig1_study_area.png"); plt.close(fig)


def fig2(root, d, te, y, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.28))
    for m, s in STYLE.items():
        p = seed_mean(root / "results" / "runs", "temporal", m, te)
        pr, rc, _ = precision_recall_curve(y, p)
        a.step(rc, pr, where="post", c=s["c"], ls=s["ls"], lw=1.4 if m in ("cnn", "lstm", "rf", "logreg") else 1.0,
               label=f'{s["label"]} ({average_precision_score(y, p):.3f})')
    a.axhline(y.mean(), c=INK2, lw=0.6, ls=(0, (1, 2)))
    a.text(0.99, y.mean() - 0.006, f"base rate {y.mean():.3f}", ha="right", va="top", fontsize=6.5, color=INK2)
    a.set(xlabel="Recall (POD)", ylabel="Precision", xlim=(0, 1), ylim=(0, 0.42))
    a.grid(c=GRID, lw=0.5); a.set_axisbelow(True)
    a.legend(fontsize=6, loc="upper right", title="PR-AUC", title_fontsize=6)
    a.set_title("(a) Test period 2021–2025", fontsize=8, loc="left")

    r = pd.read_csv(root / "results_protocol" / "protocol_runs.csv")
    protos = ["A_strict", "B_random", "C_scale_all", "D_no_weights", "E_same_day", "F_strict_same_day"]
    ticks = ["A\nstrict", "B\nrandom\nsplit", "C\nscaling\non all", "D\nno\nweights", "E\n+flood-\nday rain", "F\nA + flood-\nday rain"]
    for k, m in enumerate(["cnn", "lstm", "rf", "logreg"]):
        g = r[r.model == m].groupby("protocol")["prauc"].agg(["mean", "std"]).reindex(protos)
        x = np.arange(6) + (k - 1.5) * 0.14
        s = STYLE[m]
        b.errorbar(x, g["mean"], yerr=g["std"].fillna(0), fmt=s["m"], ms=4, c=s["c"], ecolor=s["c"],
                   elinewidth=0.8, capsize=0, mec="white", mew=0.5, label=s["label"])
    b.axhline(y.mean(), c=INK2, lw=0.6, ls=(0, (1, 2)))
    b.axvspan(3.5, 5.5, color="#f2f2f2", zorder=0)
    b.text(4.5, 0.245, "input contains\nthe flood day's rain", ha="center", va="top", fontsize=6, color=INK2)
    b.set_xticks(range(6)); b.set_xticklabels(ticks, fontsize=6)
    b.set(ylabel="Test PR-AUC", ylim=(0, 0.25), xlim=(-0.5, 5.5))
    b.grid(axis="y", c=GRID, lw=0.5); b.set_axisbelow(True)
    b.legend(fontsize=6, loc="upper left", ncol=2)
    b.set_title("(b) Evaluation protocols (mean ± SD, 5 seeds)", fontsize=8, loc="left")
    fig.savefig(out / "fig2_pr_and_protocols.png"); plt.close(fig)


def fig3(root, rain_file, C, out):
    det = pd.read_csv(root / "results" / "test_flood_days_detected.csv", parse_dates=["date"])
    z = np.load(rain_file)
    pos = pd.Series(np.arange(len(z["dates"])), index=pd.to_datetime(z["dates"]))
    w = C["CATCHMENT_W"] / C["CATCHMENT_W"].sum()
    grid = z["rain"][:, C["ROWS8"], C["COLS8"]]
    det["flood_day_mm"] = (grid[pos[det["date"]].to_numpy()] * w).sum((1, 2))
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    lim = 1 + max(det.catchment_rain_day_d_mm.max(), det.flood_day_mm.max())
    ax.plot([0.3, lim], [0.3, lim], c=INK2, lw=0.6, ls=(0, (1, 2)))
    ax.text(0.9, 1.25, "equal rain", rotation=45, fontsize=6, color=INK2)
    for caught, c, mk, lab in [(1, "#257de0", "o", "Detected by CNN"), (0, "#f47230", "x", "Missed by CNN")]:
        s = det[det.cnn == caught]
        ax.scatter(s.catchment_rain_day_d_mm + 0.3, s.flood_day_mm + 0.3, s=16 if mk == "o" else 18, c=c, marker=mk,
                   lw=0.9 if mk == "x" else 0.5, edgecolors="white" if mk == "o" else None,
                   label=f"{lab} (n = {len(s)})")
    ax.set(xscale="log", yscale="log", xlim=(0.25, lim), ylim=(0.25, lim),
           xlabel="Catchment rain on issue day $d$ (mm, +0.3)", ylabel="Catchment rain on flood day $d$+1 (mm, +0.3)")
    ax.grid(c=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, loc="lower right", bbox_to_anchor=(1, 0.08))
    fig.savefig(out / "fig3_rain_caught_missed.png"); plt.close(fig)
    above = (det.flood_day_mm > det.catchment_rain_day_d_mm).mean()
    print(f"fig3: {len(det)} floods; flood-day rain > issue-day rain in {above:.0%}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--rain", type=Path, required=True)
    a.add_argument("--geo", type=Path)
    cfg = a.parse_args()
    out = cfg.root / "figures"
    C = study_constants(cfg.root)
    d, te, y = targets(cfg.root)
    if cfg.geo:
        fig1(cfg.root, cfg.geo, C, out)
    fig2(cfg.root, d, te, y, out)
    fig3(cfg.root, cfg.rain, C, out)
    print("saved in", out)
