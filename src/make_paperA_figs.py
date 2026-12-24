"""Figures for Paper A (journal versions: no titles, captions go in the manuscript).

    python make_paperA_figs.py        -> results/paperA_figs/fig1..fig7.png  (300 dpi)
Reads only the results/ CSVs (or TRACE_OUT_DIR).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import TwoSlopeNorm

import config as C

R = C.OUT_DIR
OUT = os.path.join(R, "paperA_figs")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREY, DARK = "#1f5fa8", "#c9772b", "#9a9a9a", "#222222"
DSN = {"cc": "European CC", "ieee": "IEEE-CIS", "paysim": "PaySim", "sparkov": "Sparkov", "baf": "BAF"}
DS = ["cc", "ieee", "paysim", "sparkov", "baf"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="#eef3fa", ec=BLUE, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=DARK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1))


def fig1_prisma():
    fig, ax = plt.subplots(figsize=(6.3, 3.3)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0.04, 0.95)
    box(ax, 0.05, 0.80, 0.42, 0.13, "Records in the literature base\n(n = 110 unique papers)")
    box(ax, 0.05, 0.56, 0.42, 0.13, "Records screened on title, abstract\nand full text (n = 110)")
    box(ax, 0.58, 0.50, 0.38, 0.25, "Excluded (n = 36)\nReviews / surveys: 18\nConceptual / qualitative: 6\nNot fraud or no fraud data: 11\nDataset resource: 1",
        fc="#f6f6f6", ec=GREY)
    box(ax, 0.05, 0.32, 0.42, 0.13, "Empirical fraud-detection studies\nincluded (n = 74)")
    box(ax, 0.58, 0.24, 0.38, 0.17, "Not coded in full (n = 15)\nAbstract only: 13\nFull text not retrieved: 2", fc="#f6f6f6", ec=GREY)
    box(ax, 0.05, 0.06, 0.42, 0.14, "Coded from full text and used in\nthe protocol audit (n = 59)", bold=True)
    arrow(ax, 0.26, 0.80, 0.26, 0.69); arrow(ax, 0.26, 0.56, 0.26, 0.45); arrow(ax, 0.26, 0.32, 0.26, 0.20)
    arrow(ax, 0.47, 0.625, 0.58, 0.625); arrow(ax, 0.47, 0.30, 0.58, 0.30)
    save(fig, "fig1_prisma.png")


def fig2_pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 1.6)); ax.axis("off"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(0.1, 0.94)
    items = ["Five datasets\n(+ 5 BAF\nvariants)", "Chronological\nsplit; fit on\ntrain only",
             "Imbalance\nhandling:\n8 methods\n+ selector", "Detectors:\nLR, RF, ET,\nHGB, CS-HStack",
             "Test at real\nfraud rate;\n5 seeds"]
    w, gap = 0.162, 0.045
    for i, t in enumerate(items):
        x = 0.005 + i * (w + gap)
        box(ax, x, 0.22, w, 0.62, t, fc="#eef3fa" if i in (2, 3) else "#f7f9fc", fs=7.5)
        if i < len(items) - 1:
            arrow(ax, x + w + 0.011, 0.53, x + w + gap - 0.011, 0.53)
    save(fig, "fig2_pipeline.png")


def fig3_audit():
    rows = [("Time-aware (chronological) split", 11, 59), ("Resampling before split or contradictory", 11, 39),
            ("Resampling placement not stated", 24, 39), ("Accuracy as headline metric", 27, 59),
            ("PR-AUC reported", 11, 59), ("MCC reported", 3, 59), ("Repeated runs or variance", 19, 59),
            ("More than one dataset", 16, 59), ("Code released", 8, 59)]
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    y = np.arange(len(rows))[::-1]
    v = [100 * a / b for _, a, b in rows]
    ax.barh(y, v, color=BLUE, height=0.6)
    for yi, (lab, a, b), vi in zip(y, rows, v):
        ax.text(vi + 1.2, yi, f"{vi:.0f}%  ({a}/{b})", va="center", fontsize=7.5)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 100); ax.set_xlabel("Share of coded studies (%)")
    ax.tick_params(axis="y", length=0)
    save(fig, "fig3_audit.png")


def fig4_repro():
    rp = pd.read_csv(os.path.join(R, "repro_runs.csv"))
    p = rp.pivot_table(index="pipeline", columns="protocol", values="f1")
    p = p.drop(index=[i for i in p.index if i.startswith("Albalawi") and "(RF)" in i], errors="ignore")
    p = p.sort_values("corrected")
    lab = [s.replace(" et al.", "").replace(" (XGB -> HGB)", " (XGBoost)").replace("Albalawi & Dardouri", "Albalawi")
           .replace("Almalki & Masud", "Almalki").replace("Hayat & Magnier", "Hayat") for s in p.index]
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    y = np.arange(len(p))
    ax.hlines(y, p["corrected"], p["as_published"], color="#cccccc", lw=2, zorder=1)
    ax.scatter(p["as_published"], y, color=GREY, s=30, zorder=2, label="As published (leaky protocol)")
    ax.scatter(p["corrected"], y, color=BLUE, s=30, zorder=3, label="Leakage-free protocol")
    for yi, (a, c) in enumerate(zip(p["as_published"], p["corrected"])):
        ax.text(c - 0.02, yi, f"{c:.2f}", ha="right", va="center", fontsize=7.5, color=BLUE)
    ax.set_yticks(y, lab); ax.set_xlim(0, 1.05); ax.set_xlabel("Test F1 at threshold 0.5")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.32), ncol=2)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig4_reproduction.png")


def fig5_imbalance():
    o2 = pd.read_csv(os.path.join(R, "o2_runs.csv"))
    h = o2[(o2.model == "hgb") & o2.dataset.isin(DS)]
    pt = h.pivot_table(index="method", columns="dataset", values="pr_auc", aggfunc="mean")[DS]
    d = pt.sub(pt.loc["none"], axis=1).drop(index="none")
    order = ["ec_smote", "smote", "smote_tomek", "smote_enn", "adasyn", "borderline", "class_weights"]
    nm = {"ec_smote": "EC-SMOTE (ours)", "smote": "SMOTE", "smote_tomek": "SMOTE-Tomek", "smote_enn": "SMOTE-ENN",
          "adasyn": "ADASYN", "borderline": "Borderline-SMOTE", "class_weights": "Class weights"}
    d = d.loc[order]
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    im = ax.imshow(d.values, cmap="RdBu", norm=TwoSlopeNorm(vmin=-0.05, vcenter=0, vmax=0.05), aspect="auto")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.values[i, j]
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.032 else DARK)
    ax.set_xticks(range(len(DS)), [DSN[x] for x in DS]); ax.set_yticks(range(len(order)), [nm[o] for o in order])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("PR-AUC minus no resampling"); cb.outline.set_visible(False)
    save(fig, "fig5_imbalance.png")


def fig6_detectors():
    o3 = pd.read_csv(os.path.join(R, "o3_runs.csv"))
    m = o3.groupby(["dataset", "detector"]).pr_auc.agg(["mean", "std"]).reset_index()
    dets = ["lr", "rf", "et", "hgb", "cshstack"]; nm = {"lr": "LR", "rf": "RF", "et": "ET", "hgb": "HGB", "cshstack": "CS-HStack (ours)"}
    col = {"lr": "#d9d9d9", "rf": "#b3b3b3", "et": "#8c8c8c", "hgb": "#5e5e5e", "cshstack": BLUE}
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    x = np.arange(len(DS)); w = 0.16
    for k, dt in enumerate(dets):
        mm = [m[(m.dataset == d) & (m.detector == dt)]["mean"].iloc[0] for d in DS]
        ss = [m[(m.dataset == d) & (m.detector == dt)]["std"].iloc[0] for d in DS]
        ax.bar(x + (k - 2) * w, mm, w * 0.92, yerr=ss, color=col[dt], label=nm[dt], error_kw=dict(lw=0.6, capsize=1.5))
    ax.set_xticks(x, [DSN[d] for d in DS]); ax.set_ylabel("Test PR-AUC (mean ± sd, 5 seeds)"); ax.set_ylim(0, 1.08)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1)
    save(fig, "fig6_detectors.png")


def fig7_headtohead():
    f = os.path.join(R, "compare_summary.csv")
    if not os.path.exists(f):
        print("skip fig7 (run summarise_compare.py first)"); return
    S = pd.read_csv(f)
    lab = {"hayat_mlp": "Hayat 2025: SMOTE + MLP", "iqbal_rf": "Iqbal / Albalawi 2025: SMOTE + RF",
           "iqbal_xgb": "Iqbal 2025: SMOTE + XGBoost", "albalawi_lr": "Albalawi 2025: SMOTE + LR",
           "albalawi_dt": "Albalawi 2025: SMOTE + tree", "almalki_stack": "Almalki 2025: SMOTE + stacking",
           "talukder_iht": "Talukder 2024: IHT + ensemble", "ileberi_garf": "Ileberi 2022: GA + RF",
           "wu_cwboost": "Wu 2026: weighted boosting", "swaqeeb_xgb": "Swaqeeb 2026: XGBoost"}
    M = S.set_index(S.dataset + "|" + S.pipeline)
    rows = S.groupby("pipeline").theirs_pr_auc.mean().sort_values(ascending=False).index.tolist()
    Z = np.full((len(rows), len(DS)), np.nan)
    for i, p in enumerate(rows):
        for j, d in enumerate(DS):
            if f"{d}|{p}" in M.index:
                Z[i, j] = M.loc[f"{d}|{p}", "diff_seedavg"]
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    im = ax.imshow(np.clip(Z, -0.1, 0.1), cmap="RdBu", norm=TwoSlopeNorm(vmin=-0.1, vcenter=0, vmax=0.1), aspect="auto")
    for i, p in enumerate(rows):
        for j, d in enumerate(DS):
            k = f"{d}|{p}"
            if k not in M.index:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="white", hatch="///", ec="#cccccc", lw=0))
                ax.text(j, i, "n.r.", ha="center", va="center", fontsize=7, color="#777777"); continue
            r = M.loc[k]; v = r.diff_seedavg
            t = (f"{v:+.3f}" if abs(v) < 0.01 else f"{v:+.2f}") + {"win": "", "tie": "\ntie", "loss": "\nloss"}[r.result]
            ax.text(j, i, t, ha="center", va="center", fontsize=7, linespacing=0.9,
                    color="white" if abs(np.clip(v, -.1, .1)) > 0.065 else DARK, fontweight="bold" if r.result == "win" else "normal")
    ax.set_xticks(range(len(DS)), [DSN[d] for d in DS]); ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [lab[p] for p in rows]); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(DS)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[-0.1, -0.05, 0, 0.05, 0.1])
    cb.set_label("PR-AUC gain of CS-HStack"); cb.outline.set_visible(False)
    save(fig, "fig7_headtohead.png")


if __name__ == "__main__":
    fig1_prisma(); fig2_pipeline(); fig3_audit(); fig4_repro(); fig5_imbalance(); fig6_detectors(); fig7_headtohead()
    print(sorted(os.listdir(OUT)))
