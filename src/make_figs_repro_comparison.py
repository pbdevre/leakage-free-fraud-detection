"""Figures 4 and 7 of the paper.
Fig 4: F1 (validation-chosen threshold) of the seven documented pipelines along the reproduction ladder.
Fig 7: PR-AUC gain of CS-HStack over each rebuilt pipeline (documented settings), Holm-corrected marks.
Output: results/paperA_figs/fig4_reproduction_rev.png, fig7_headtohead_rev.png"""
import os, numpy as np, pandas as pd
from make_paperA_figs import plt, save, BLUE, ORANGE, GREY, DARK, DSN, DS, TwoSlopeNorm, R

# ---------- Fig 4
t = pd.read_csv(os.path.join(R, "repro_v2_table3.csv"))
t = t[t.threshold == "validation"]
order = ["Albalawi and Dardouri 2025: SMOTE + DT Albalawi and Dardouri (2025)", "Almalki and Masud 2025: SMOTE + stacked boosting Almalki and Masud (2025)",
         "Hayat & Magnier 2025: SMOTE + MLP Hayat and Magnier (2025)", "Albalawi and Dardouri 2025: SMOTE + LR Albalawi and Dardouri (2025)",
         "Iqbal et al. 2025: SMOTE + XGBoost Iqbal et al. (2025)", "Albalawi and Dardouri 2025: SMOTE + RF Albalawi and Dardouri (2025)",
         "Iqbal et al. 2025: SMOTE + RF Iqbal et al. (2025)"]
lab = ["Albalawi: SMOTE + tree", "Almalki: SMOTE + stacking (IEEE-CIS)", "Hayat: SMOTE + MLP",
       "Albalawi: SMOTE + LR", "Iqbal: SMOTE + XGBoost", "Albalawi: SMOTE + RF", "Iqbal: SMOTE + RF"]
lev = [("L0", "L0 contaminated control", "#555555", "s"), ("L1", "L1 SMOTE before split (real test rows)", ORANGE, "^"),
       ("L2", "L2 SMOTE on training rows (same test rows)", BLUE, "o"), ("L2b", "L2b same model, balanced real test", "#7fb0dd", "D"),
       ("L3", "L3 chronological protocol", "#2b8a3e", "v")]
fig, ax = plt.subplots(figsize=(6.3, 3.4))
y = np.arange(len(order))
for p_i, p in enumerate(order):
    v = t[t.pipeline == p].set_index("level").f1_mean
    ax.hlines(p_i, v.min(), v.max(), color="#dddddd", lw=2, zorder=1)
for k, (L, name, col, mk) in enumerate(lev):
    xs = [t[(t.pipeline == p) & (t.level == L)].f1_mean.iloc[0] for p in order]
    ax.scatter(xs, y + (k - 2) * 0.09, color=col, marker=mk, s=22, zorder=3, label=name)
ax.set_yticks(y, lab); ax.set_xlim(0.3, 1.02); ax.set_xlabel("Test F1 at the validation-chosen threshold (mean of five seeds)")
ax.tick_params(axis="y", length=0)
ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=2, fontsize=7.5)
save(fig, "fig4_reproduction_rev.png")

# ---------- Fig 7
S = pd.read_csv(os.path.join(R, "h2h_doc.csv"))
lab7 = {"wu_plain": "Wu 2026: XGBoost", "wu_classwt": "Wu 2026: class-weighted XGBoost", "swaqeeb_xgb": "Swaqeeb 2026: XGBoost",
        "iqbal_xgb": "Iqbal 2025: SMOTE + XGBoost", "almalki_stack": "Almalki 2025: SMOTE + stacking",
        "iqbal_rf": "Iqbal 2025: SMOTE + RF", "albalawi_rf": "Albalawi 2025: SMOTE + RF", "hayat_mlp": "Hayat 2025: SMOTE + MLP",
        "albalawi_lr": "Albalawi 2025: SMOTE + LR", "albalawi_dt": "Albalawi 2025: SMOTE + tree"}
M = S.set_index(S.dataset + "|" + S.pipeline)
rows = S.groupby("pipeline").ap_mean_per_seed.mean().sort_values(ascending=False).index.tolist()
Z = np.array([[M.loc[f"{d}|{p}", "diff_seedavg"] for d in DS] for p in rows])
fig, ax = plt.subplots(figsize=(6.3, 3.9))
im = ax.imshow(np.clip(Z, -0.1, 0.1), cmap="RdBu", norm=TwoSlopeNorm(vmin=-0.1, vcenter=0, vmax=0.1), aspect="auto")
for i, p in enumerate(rows):
    for j, d in enumerate(DS):
        r = M.loc[f"{d}|{p}"]; v = r.diff_seedavg
        t_ = (f"{v:+.3f}" if abs(v) < 0.01 else f"{v:+.2f}") + ("" if r.res == "W" else "\nn.s.")
        ax.text(j, i, t_, ha="center", va="center", fontsize=7, linespacing=0.9,
                color="white" if abs(np.clip(v, -.1, .1)) > 0.065 else DARK, fontweight="bold" if r.res == "W" else "normal")
ax.set_xticks(range(len(DS)), [DSN[d] for d in DS]); ax.xaxis.tick_top()
ax.set_yticks(range(len(rows)), [lab7[p] for p in rows]); ax.tick_params(length=0)
for s_ in ax.spines.values(): s_.set_visible(False)
ax.set_xticks(np.arange(-.5, len(DS)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[-0.1, -0.05, 0, 0.05, 0.1])
cb.set_label("PR-AUC gain of CS-HStack"); cb.outline.set_visible(False)
save(fig, "fig7_headtohead_rev.png")
print("ok")
