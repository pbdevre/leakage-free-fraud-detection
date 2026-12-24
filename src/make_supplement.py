import json, pandas as pd, numpy as np
R='results/'; L='results/'
DSN={"cc":"European CC","ieee":"IEEE-CIS","paysim":"PaySim","sparkov":"Sparkov","baf":"BAF"}; DS=list(DSN)
def md(df, floatfmt=4):
    df=df.copy()
    for c in df.columns:
        if df[c].dtype.kind=='f': df[c]=df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    h='| '+' | '.join(map(str,df.columns))+' |\n|'+'---|'*len(df.columns)+'\n'
    return h+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in df.values)+'\n'
o=["---\ntitle: \"Supplementary Material\"\nsubtitle: \"Leakage-Free Evaluation of Financial Fraud Detection: Revealing Inflated Performance and Benchmarking Imbalance Handling through Explanation-Consistent Oversampling and Cost-Sensitive Stacking\"\n---\n",
"Pankaj Bharat Devre, Deepika Shekhawat. All values come from the released scripts and seeds; reference numbers follow the main text.\n"]
# S1
o.append("# Table S1. Configuration crosswalk for the published pipelines\n")
o.append("""| Pipeline | Source documents | Rebuilt with | Settings chosen on validation (seed 0) |
|---|---|---|---|
| Iqbal et al. Iqbal et al. (2025) SMOTE + RF | 80/20; SMOTE on training set (Sec. 3.2.1, 4.1) but before split in Sec. 3.6.5; CV F1 0.9998, test F1 0.9159 | RandomForest 500 trees, no depth limit, no scaling; SMOTE 1:1 | 500 trees on CC; 100 trees on larger datasets (compute) |
| Iqbal et al. Iqbal et al. (2025) SMOTE + XGBoost | lr 0.05, 300 trees, depth 6 (5 in Sec. 3.6.7), scale_pos_weight 10 | XGBoost 3.5 (hist), documented; tuned version on a 6-point grid | see Table S1b |
| Albalawi and Dardouri Albalawi and Dardouri (2025) SMOTE + RF / DT / LR | standardised; SMOTE on training data; stratified holdout; grids only | paper's grids, chosen on validation | see Table S1b |
| Almalki and Masud [48] SMOTE + stacking | 80/20; SMOTE in CV folds (Sec. 3.7); threshold from validation F1 ≈ 0.44; test counts ≈ 50% fraud | XGBoost + LightGBM 4.7 + CatBoost (300 rounds each), XGBoost meta-learner, 5-fold | documented settings |
| Hayat and Magnier Hayat and Magnier (2025) SMOTE + MLP | leaky version deliberate; corrected version SMOTE after split | MLP 1 × 32 ReLU, Adam 10⁻³, batch 32, 20 epochs, standardised | documented settings |
| Wu Wu (2026) XGBoost / class-weighted XGBoost | chronological; 500 trees, depth 7, lr 0.05, subsample and colsample 0.8; class weight n_neg/n_pos; own lagged features | XGBoost on our feature sets (lagged features of Wu (2026) not reproduced) | see Table S1b |
| Swaqeeb [60] XGBoost | chronological; no resampling; settings not reported | XGBoost library defaults; tuned version | see Table S1b |
| Talukder et al. [6] IHT + ensemble | IHT undersampling, soft-voting ensemble | own implementation (code not released); unchanged from first version | — |
| Ileberi et al. [49] GA + RF | genetic feature selection + RF | own implementation; CC only; unchanged from first version | — |
""")
C2=pd.read_csv(L+'compare_v2_summary.csv')
t=C2[['dataset','pipeline','version','params']].copy(); t['dataset']=t.dataset.map(DSN)
o.append("\n**Table S1b. Settings used per dataset** (doc = documented; tuned = 6-point validation grid; grid = paper's own grid)\n\n"+md(t))
# S2
T3=pd.read_csv(R+'repro_v2_table3.csv')
x=T3[T3.threshold=='0.5'].pivot_table(index='pipeline',columns='level',values='f1_mean').round(3).reset_index()
o.append("\n# Table S2. Reproduction ladder: F1 at the fixed 0.5 threshold (mean of five seeds) and seed-level values\n\n"+md(x,3))
sl=pd.read_csv(R+'repro_v2_seedlevel.csv')[['pipeline','level','threshold','seed','accuracy','precision','recall','f1','pr_auc','test_fraud_share']]
o.append("\n**Table S2b. Seed-level values**\n\n"+md(sl,4))
# S3
F=json.load(open(L+'features.json'))
o.append("\n# Table S3. Model features per dataset\n\n"+"\n".join(f"- **{DSN[k]}** ({len(v)}): "+", ".join(v) for k,v in F.items())+"\n\nEuropean CC: Time is used only to order and split. IEEE-CIS: frequency-encoded categorical fields and median imputation with missing-value indicators, fitted on the training split.\n")
# S4
S4=pd.read_csv(R+'split_sensitivity.csv').drop_duplicates(['setting','detector','seed'],keep='last').groupby(['setting','detector']).pr_auc.agg(['mean','std','count']).reset_index()
o.append("\n# Table S4. Tie-aligned PaySim split and label-delay sensitivity (test PR-AUC)\n\n"+md(S4))
# S5
f=pd.read_csv(R+'foldwise_check.csv'); oo=pd.read_csv(R+'o3_runs.csv'); oo=oo[(oo.detector=='cshstack')&(oo.dataset=='ieee')][['seed','pr_auc']]
m=f[['seed','pr_auc']].merge(oo,on='seed',suffixes=('_foldwise','_main')); m['difference']=m.pr_auc_foldwise-m.pr_auc_main
o.append("\n# Table S5. CS-HStack on IEEE-CIS with encoders and imputers refitted inside each out-of-fold fold\n\n"+md(m))
# S6
cnt=pd.read_csv(R+'oversampler_counts.csv')
e=cnt[cnt.m=='ec_smote'][['ds','seed','frauds','legit','ratio','cand','F1','F2','tau','surv','syn','rej']]
o.append("\n# Table S6. EC-SMOTE counts per dataset and seed (main runs)\n\nColumns: training frauds and legitimate rows after resampling, final ratio, candidates, F1 and F2 passes, τ, survivors, synthetic frauds added, rejection rate.\n\n"+md(e,3))
cl=cnt[cnt.m.isin(['smote','smote_enn','smote_tomek','adasyn','borderline'])].groupby(['ds','m'])[['ratio','maj_removed']].mean().reset_index()
o.append("\n**Table S6b. Final fraud-to-legitimate ratio and legitimate rows removed by the cleaning methods (mean over seeds)**\n\n"+md(cl,4))
# S7
t4=pd.read_csv(R+'revA_table4.csv').pivot(index='method',columns='dataset',values='ap_of_mean_scores')[DS].reset_index()
o.append("\n# Table S7. Test PR-AUC of the imbalance methods as AP of seed-averaged scores\n\n"+md(t4))
o.append("\n# File S8. Audit codebook and paper-level coding\n\nProvided as the spreadsheet Supplementary_S8_audit_coding_59.xlsx (59 full-text studies, eleven items, supporting passage for every coded item).\n")
o.append("\n# Table S9. Inter-rater agreement\n\n[AUTHOR: insert agreement and Cohen's κ per item for the 12-study sample, or delete this table if no second coder.]\n")
# S10
fam=pd.read_csv(R+'revA_families.csv'); o.append("\n# Table S10. Paired bootstrap families (transaction level, B = 1000, +1-corrected p, Holm within dataset and family)\n\n"+md(fam))
bb=pd.read_csv(R+'revA_bootstrap.csv'); o.append("\n**Table S10b. Headline contrasts under transaction, time-block and account-cluster bootstrap**\n\nNote: the published-pipeline rows refer to the comparators of the first version; the rebuilt comparators are tested in Table S10c.\n\n"+md(bb))
h=pd.read_csv(L+'h2h_doc.csv')[['dataset','pipeline','version','ap_mean_per_seed','diff_seedavg','ci_low','ci_high','p','p_holm2','res']]
o.append("\n**Table S10c. CS-HStack against the rebuilt pipelines (documented settings; Holm across the ten pipelines per dataset; W = CS-HStack better, NS = not significant)**\n\n"+md(h))
ht=pd.read_csv(L+'h2h_tuned.csv')[['dataset','pipeline','ap_mean_per_seed','diff_seedavg','ci_low','ci_high','p','p_holm2','res']]
o.append("\n**Table S10d. Against the tuned versions** (the tuned XGBoost of [60] coincides with the tuned version of Wu (2026) without class weights and is not repeated)\n\n"+md(ht))
# S11
b=pd.read_csv(R+'revA_budgets.csv').pivot_table(index=['dataset','model'],columns='budget',values='recall').reset_index()
o.append("\n# Table S11. Recall at several review budgets (seed-averaged scores; budget as a multiple of the main budget, or equal to the test fraud rate)\n\n"+md(b,3))
eh=pd.read_csv(R+'revA_entity_holdout.csv'); o.append("\n**Table S11b. IEEE-CIS entity-holdout stress test (pseudo-entity card1 + card2 + addr1 + P_emaildomain)**\n\n"+md(eh))
# S12
fc=pd.read_csv(R+'forward_chain.csv').groupby(['dataset','origin','detector']).pr_auc.agg(['mean','std','count']).reset_index()
o.append("\n# Table S12. Forward-chaining origins (test PR-AUC, three seeds)\n\nBAF origin A: months 0–3 / 4 / 5; origin B: 0–4 / 5 / 6. IEEE-CIS origin A: 0–20% / 20–40% / 40–60%; origin B: 0–40% / 40–60% / 60–80%.\n\n"+md(fc))
sa=pd.read_csv(R+'stack_ablation_summary.csv'); o.append("\n**Table S12b. CS-HStack ablation with calibration (mean over seeds)**\n\n"+md(sa,4))
sc=pd.read_csv(R+'stack_cost.csv'); o.append("\n**Table S12c. Realised test cost per 1,000 transactions (threshold chosen on validation to minimise c·FN + FP)**\n\n"+md(sc,2))
E=pd.read_csv(L+'ec_ablation.csv').groupby(['dataset','variant'])[['pr_auc','pass_rate','expl_cos_vs_none','expl_top5_jaccard_vs_none']].mean().reset_index()
o.append("\n**Table S13. EC-SMOTE filter ablation, all measures (mean of five seeds)**\n\n"+md(E,4))
cp=pd.read_csv(L+'ec_compactness.csv'); o.append("\n**Table S14. Local compactness of training frauds**\n\n"+md(cp,3))
open('results/Supplementary_PaperA_rev1.md','w').write("\n".join(o))
print('ok')
