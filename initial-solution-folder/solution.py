"""
ZERO DAY - Quantum Hack 2026 | Fraud detection
Usage:  python solution.py [data_dir] [out_dir]      (defaults: current folder)
Needs:  pandas, numpy, scikit-learn only.

Design (why it looks like this):
  * Features are ~independent and the signal is additive + noisy -> a regularised
    logistic model on well-shaped features beats deep trees; a shallow GBM adds a
    little diversity, so we blend 0.7 LR + 0.3 GBM.
  * F1 depends mostly on the decision threshold -> choose it from repeated
    out-of-fold predictions on a *smoothed* F1 curve, not from one noisy argmax.
  * Final labels = top-q% of test scores, where q is the OOF flag-rate at the chosen
    threshold (robust to calibration drift; adversarial AUC train-vs-test = 0.49).
"""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
SEEDS, FOLDS = (0, 1, 2, 3, 4), 5

tr = pd.read_csv(f"{DATA}/train.csv")
te = pd.read_csv(f"{DATA}/test.csv")
ss = pd.read_csv(f"{DATA}/sample_submission.csv")
y = tr["fraud"].values


# ---------------------------------------------------------------- features
def feats_lr(d):
    """Scorecard-style features: domain flags + raw risk signals."""
    d = d.copy()
    r = d.amount / d.average_transaction_amount
    f = pd.DataFrame(index=d.index)
    f["log_amount"] = np.log1p(d.amount)
    f["log_ratio"] = np.log(r)
    f["ratio_gt3"] = (r > 3).astype(int)
    f["ratio_gt2"] = (r > 2).astype(int)
    f["ratio_gt5"] = (r > 5).astype(int)
    for c in ["new_device", "failed_attempts", "location_risk", "merchant_risk",
              "account_age_days", "transactions_last_1h", "international_transaction"]:
        f[c] = d[c]
    f["night"] = d.transaction_hour.isin([0, 1, 2, 3, 4]).astype(int)
    f["night_wide"] = ((d.transaction_hour <= 4) | (d.transaction_hour >= 23)).astype(int)
    f["acct_lt90"] = (d.account_age_days < 90).astype(int)
    f["acct_lt365"] = (d.account_age_days < 365).astype(int)
    f["loc_gt70"] = (d.location_risk > 70).astype(int)
    f["mer_gt70"] = (d.merchant_risk > 70).astype(int)
    f["loc_gt50"] = (d.location_risk > 50).astype(int)
    f["mer_gt50"] = (d.merchant_risk > 50).astype(int)
    f["fa_ge2"] = (d.failed_attempts >= 2).astype(int)
    f["tx_ge3"] = (d.transactions_last_1h >= 3).astype(int)
    f["tx_ge4"] = (d.transactions_last_1h >= 4).astype(int)
    f["wallet"] = (d.transaction_type == "Wallet").astype(int)
    f["dev_other_mac"] = d.device_type.isin(["Other", "Mac"]).astype(int)
    for c in ["location_risk", "merchant_risk", "average_transaction_amount", "device_type"]:
        f[c + "_na"] = d[c].isna().astype(int)
    return f


def feats_gbm(d):
    d = d.copy()
    d["ratio"] = d.amount / d.average_transaction_amount
    d["log_amount"] = np.log1p(d.amount)
    d["night"] = d.transaction_hour.isin([0, 1, 2, 3, 4]).astype(int)
    for c in ["location_risk", "merchant_risk", "average_transaction_amount", "device_type"]:
        d[c + "_na"] = d[c].isna().astype(int)
    d = d.drop(columns=["transaction_id", "fraud"], errors="ignore")
    return pd.get_dummies(d, columns=["transaction_type", "device_type"], dtype=int)


XL_tr, XL_te = feats_lr(tr), feats_lr(te)
XG_tr, XG_te = feats_gbm(tr), feats_gbm(te)
XG_te = XG_te.reindex(columns=XG_tr.columns, fill_value=0)


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.05, max_iter=4000))


def make_gbm(seed=0):
    return HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=400,
                                          l2_regularization=2.0, min_samples_leaf=60,
                                          random_state=seed)


W_LR = 0.7

# ---------------------------------------------------------------- repeated OOF
oof = np.zeros((len(SEEDS), len(tr)))
for si, s in enumerate(SEEDS):
    for a, b in StratifiedKFold(FOLDS, shuffle=True, random_state=s).split(XL_tr, y):
        p_lr = make_lr().fit(XL_tr.iloc[a], y[a]).predict_proba(XL_tr.iloc[b])[:, 1]
        p_gb = make_gbm(s).fit(XG_tr.iloc[a], y[a]).predict_proba(XG_tr.iloc[b])[:, 1]
        oof[si, b] = W_LR * p_lr + (1 - W_LR) * p_gb

print(f"OOF ROC-AUC {np.mean([roc_auc_score(y, o) for o in oof]):.4f} | "
      f"PR-AUC {np.mean([average_precision_score(y, o) for o in oof]):.4f}")

# ---------------------------------------------------------------- threshold (smoothed)
grid = np.round(np.arange(0.10, 0.34, 0.005), 3)
f1_curve = np.array([np.mean([f1_score(y, (o >= t).astype(int)) for o in oof]) for t in grid])
smooth = np.convolve(f1_curve, np.ones(5) / 5, mode="same")          # +-0.01 window
smooth[:2], smooth[-2:] = -1, -1
best = int(np.argmax(smooth))
THR = float(grid[best])
flag_rate = float(np.mean([(o >= THR).mean() for o in oof]))
prec = np.mean([((o >= THR) & (y == 1)).sum() / max((o >= THR).sum(), 1) for o in oof])
rec = np.mean([((o >= THR) & (y == 1)).sum() / y.sum() for o in oof])
print(f"chosen threshold {THR:.3f} | OOF F1 {f1_curve[best]:.4f} (smoothed {smooth[best]:.4f}) | "
      f"precision {prec:.3f} recall {rec:.3f} | flag-rate {flag_rate:.1%}")

# ---------------------------------------------------------------- final fit (seed-bagged) + predict
scores = np.zeros(len(te))
for s in SEEDS:
    p_lr = make_lr().fit(XL_tr, y).predict_proba(XL_te)[:, 1]
    p_gb = make_gbm(s).fit(XG_tr, y).predict_proba(XG_te)[:, 1]
    scores += (W_LR * p_lr + (1 - W_LR) * p_gb) / len(SEEDS)

k = int(round(flag_rate * len(te)))
pred_rank = np.zeros(len(te), dtype=int)
pred_rank[np.argsort(-scores)[:k]] = 1
pred_thr = (scores >= THR).astype(int)
print(f"test flagged: top-k rule {pred_rank.sum()} | probability-threshold rule {pred_thr.sum()} "
      f"(agreement {np.mean(pred_rank == pred_thr):.1%})")

# ---------------------------------------------------------------- write + validate submission
sub = pd.DataFrame({"transaction_id": te["transaction_id"], "fraud": pred_rank})
sub.to_csv(f"{OUT}/predictions.csv", index=False)

chk = pd.read_csv(f"{OUT}/predictions.csv")
assert list(chk.columns) == list(ss.columns) == ["transaction_id", "fraud"]
assert len(chk) == len(ss) == 2000
assert (chk.transaction_id.values == ss.transaction_id.values).all()
assert chk.fraud.isin([0, 1]).all() and chk.transaction_id.is_unique
print("predictions.csv validated:", chk.shape, "| predicted fraud =", int(chk.fraud.sum()))
