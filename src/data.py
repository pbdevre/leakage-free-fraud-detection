"""Data loading for the five datasets, following Frozen Experiment Protocol v1.

Rules applied everywhere:
- chronological split (or the dataset's own time split), never random;
- every encoder / imputer statistic is fitted on the training split only;
- validation and test keep the real fraud prevalence;
- only the training split may have legitimate rows subsampled (MAX_TRAIN_LEGIT).
"""
import os
import numpy as np
import pandas as pd
import config as C


def _chrono_split(df, time_col, fr=(0.6, 0.2)):
    df = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n = len(df)
    a, b = int(n * fr[0]), int(n * (fr[0] + fr[1]))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def _freq_encode(tr, others, cols):
    for c in cols:
        f = tr[c].astype(str).value_counts(normalize=True)
        for d in [tr] + others:
            d[c] = d[c].astype(str).map(f).fillna(0.0).astype("float32")


def _impute(tr, others, cols, indicator_min=0.05):
    added = []
    for c in cols:
        miss = tr[c].isna().mean()
        if miss >= indicator_min:
            for d in [tr] + others:
                d[c + "_na"] = d[c].isna().astype("float32")
            added.append(c + "_na")
        med = tr[c].median()
        med = 0.0 if pd.isna(med) else med
        for d in [tr] + others:
            d[c] = d[c].fillna(med)
    return added


# ---------------------------------------------------------------- loaders
def load_cc():
    df = pd.read_csv(os.path.join(C.DATA_DIR, "cc", "creditcard.csv")).drop_duplicates()
    tr, va, te = _chrono_split(df, "Time")
    feats = [f"V{i}" for i in range(1, 29)] + ["log_amount"]
    for d in (tr, va, te):
        d["log_amount"] = np.log1p(d["Amount"])
    return tr, va, te, feats, "Class", "Amount", {}


IEEE_COLS = (["TransactionID", "TransactionDT", "isFraud", "TransactionAmt", "ProductCD"]
             + [f"card{i}" for i in range(1, 7)] + ["addr1", "addr2", "dist1", "dist2",
             "P_emaildomain", "R_emaildomain"] + [f"C{i}" for i in range(1, 15)]
             + [f"D{i}" for i in range(1, 16)] + [f"M{i}" for i in range(1, 10)])


def load_ieee():
    df = pd.read_csv(os.path.join(C.DATA_DIR, "ieee", "train_transaction.csv"), usecols=IEEE_COLS)
    df = df[df["card6"] == "credit"].copy()          # credit-card rows only (as at SRC)
    df["hour"] = (df["TransactionDT"] // 3600) % 24
    df["log_amt"] = np.log1p(df["TransactionAmt"])
    tr, va, te = _chrono_split(df, "TransactionDT")
    tr, va, te = tr.copy(), va.copy(), te.copy()
    cat = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + [f"M{i}" for i in range(1, 10)]
    _freq_encode(tr, [va, te], cat)
    num = [c for c in IEEE_COLS if c not in cat + ["TransactionID", "TransactionDT", "isFraud", "TransactionAmt"]] + ["hour", "log_amt"]
    added = _impute(tr, [va, te], num)
    feats = cat + num + added
    feats.remove("card6")                             # constant after the filter
    return tr, va, te, feats, "isFraud", "TransactionAmt", {}


def load_baf(variant="Base"):
    df = pd.read_csv(os.path.join(C.DATA_DIR, "baf", f"{variant}.csv"))
    tr, va, te = df[df.month <= 5].copy(), df[df.month == 6].copy(), df[df.month == 7].copy()
    cat = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
    _freq_encode(tr, [va, te], cat)
    drop = {"fraud_bool", "month", "device_fraud_count"}   # device_fraud_count is constant
    feats = [c for c in df.columns if c not in drop]
    prot = {"age50": (te["customer_age"] >= 50).to_numpy()}
    return tr, va, te, feats, "fraud_bool", None, prot


def load_paysim():
    df = pd.read_csv(os.path.join(C.DATA_DIR, "paysim", "PS_20174392719_1491204439457_log.csv"))
    df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()
    df["is_transfer"] = (df["type"] == "TRANSFER").astype("float32")
    df["hour"] = df["step"] % 24
    df["log_amount"] = np.log1p(df["amount"])
    # isFlaggedFraud is the simulator's own rule output, dropped. Raw balances are kept;
    # no engineered balance-error features (known simulator artefact, see protocol section 2).
    feats = ["is_transfer", "hour", "log_amount", "oldbalanceOrg", "newbalanceOrig",
             "oldbalanceDest", "newbalanceDest"]
    tr, va, te = _chrono_split(df, "step")
    return tr.copy(), va.copy(), te.copy(), feats, "isFraud", "amount", {}


def load_sparkov():
    a = pd.read_csv(os.path.join(C.DATA_DIR, "sparkov", "fraudTrain.csv"))
    b = pd.read_csv(os.path.join(C.DATA_DIR, "sparkov", "fraudTest.csv"))
    a["_part"], b["_part"] = 0, 1
    df = pd.concat([a, b], ignore_index=True)
    df["t"] = pd.to_datetime(df["trans_date_trans_time"])
    df = df.sort_values("t", kind="mergesort").reset_index(drop=True)
    df["hour"] = df["t"].dt.hour
    df["dow"] = df["t"].dt.dayofweek
    df["age"] = (df["t"] - pd.to_datetime(df["dob"])).dt.days / 365.25
    df["is_female"] = (df["gender"] == "F").astype("float32")
    df["log_amt"] = np.log1p(df["amt"])
    df["log_city_pop"] = np.log1p(df["city_pop"])
    df["dist_km"] = 111.0 * np.sqrt((df["lat"] - df["merch_lat"]) ** 2
                                    + ((df["long"] - df["merch_long"]) * np.cos(np.radians(df["lat"]))) ** 2)
    # Past-only card aggregates (no look-ahead): computed on the time-ordered stream.
    g = df.groupby("cc_num", sort=False)
    df["card_n_prev"] = g.cumcount().astype("float32")
    prev_sum = g["amt"].cumsum() - df["amt"]
    df["amt_vs_card_mean"] = np.where(df["card_n_prev"] > 0, df["amt"] / (prev_sum / df["card_n_prev"].clip(lower=1)), 1.0)
    df["secs_since_prev"] = g["unix_time"].diff().fillna(1e7)
    tr_all, te = df[df._part == 0], df[df._part == 1].copy()
    cut = int(len(tr_all) * 0.8)
    tr, va = tr_all.iloc[:cut].copy(), tr_all.iloc[cut:].copy()
    cat = ["category", "state", "job"]
    _freq_encode(tr, [va, te], cat)
    feats = cat + ["hour", "dow", "age", "is_female", "log_amt", "log_city_pop", "dist_km",
                   "card_n_prev", "amt_vs_card_mean", "secs_since_prev"]
    prot = {"female": (te["gender"] == "F").to_numpy(), "age50": (te["age"] >= 50).to_numpy()}
    return tr, va, te, feats, "is_fraud", "amt", prot


LOADERS = {"cc": load_cc, "ieee": load_ieee, "baf": load_baf, "paysim": load_paysim, "sparkov": load_sparkov}
for _i, _v in enumerate(["Variant I", "Variant II", "Variant III", "Variant IV", "Variant V"], 1):
    LOADERS[f"baf_v{_i}"] = (lambda v: (lambda: load_baf(v)))(_v)   # held-out confirmation datasets


def get(name, seed=0):
    """Return a dict with float32 matrices, labels, amounts, budget and protected groups."""
    tr, va, te, feats, ycol, amtcol, prot = LOADERS[name]()
    ytr = tr[ycol].to_numpy().astype(np.int8)
    rng = np.random.default_rng(12345)              # fixed: same subsample for every seed/method
    legit = np.flatnonzero(ytr == 0)
    sub_ratio = 1.0
    if len(legit) > C.MAX_TRAIN_LEGIT:
        keep_legit = rng.choice(legit, C.MAX_TRAIN_LEGIT, replace=False)
        sub_ratio = C.MAX_TRAIN_LEGIT / len(legit)
        keep = np.sort(np.concatenate([keep_legit, np.flatnonzero(ytr == 1)]))
        tr = tr.iloc[keep]
        ytr = ytr[keep]
    f32 = lambda d: d[feats].to_numpy(dtype=np.float32)
    yva = va[ycol].to_numpy().astype(np.int8)
    yte = te[ycol].to_numpy().astype(np.int8)
    budget = C.FIXED_BUDGET.get(name)
    if budget is None:
        budget = np.ceil(2 * yva.mean() / 0.0005) * 0.0005
    return dict(name=name, feats=feats, Xtr=f32(tr), ytr=ytr, Xva=f32(va), yva=yva,
                Xte=f32(te), yte=yte,
                amt_te=None if amtcol is None else te[amtcol].to_numpy(dtype=np.float64),
                budget=float(budget), prot=prot, legit_subsample_ratio=sub_ratio)


if __name__ == "__main__":
    for n in C.DATASETS:
        d = get(n)
        print(f"{n:8s} feats={len(d['feats']):3d} train={len(d['ytr']):>9,} ({d['ytr'].sum():,} fraud, legit kept {d['legit_subsample_ratio']:.2f}) "
              f"val={len(d['yva']):>9,} ({d['yva'].mean()*100:.2f}%) test={len(d['yte']):>9,} ({d['yte'].mean()*100:.2f}%) budget={d['budget']*100:.2f}% "
              f"nan={np.isnan(d['Xtr']).sum()}")
