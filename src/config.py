"""TRACE-XAI v2 configuration (Frozen Experiment Protocol v1, 29 Nov 2026).

Edit DATA_DIR to point at the folder that holds the five dataset folders:
    cc/creditcard.csv
    ieee/train_transaction.csv
    baf/Base.csv  (+ Variant I-V.csv)
    paysim/PS_20174392719_1491204439457_log.csv
    sparkov/fraudTrain.csv, sparkov/fraudTest.csv
On Windows, e.g. set TRACE_DATA_DIR=C:\\path\\to\\data
You can also set the environment variable TRACE_DATA_DIR instead.
"""
import os

DATA_DIR = os.environ.get("TRACE_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
OUT_DIR = os.environ.get("TRACE_OUT_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))

DATASETS = ["cc", "ieee", "baf", "paysim", "sparkov"]
SEEDS = [0, 1, 2, 3, 4]

# Review budget = share of test transactions an analyst team can review.
# CC and IEEE as at SRC; others = 2 x validation prevalence rounded up to 0.05% (set in data.py).
FIXED_BUDGET = {"cc": 0.0025, "ieee": 0.08}

# Training-only cap on legitimate rows (validation/test are never subsampled).
# Protocol v1 said 1.2M; lowered to 400k for the 2-CPU machine (change log, 30 Nov 2026).
MAX_TRAIN_LEGIT = int(os.environ.get("TRACE_MAX_TRAIN_LEGIT", 400_000))

# Oversamplers bring frauds up to this share of legitimate training rows (1:10).
SAMPLING_RATIO = 0.10
SMOTE_K = 5
