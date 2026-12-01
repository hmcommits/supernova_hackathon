"""
ZERO DAY - Quantum Hack 2026 | Fraud detection  --  solution_v2.py
Usage:  python solution_v2.py [data_dir] [out_dir]        (defaults: current folder)
Needs:  pandas numpy scikit-learn            (required)
        xgboost catboost                      (optional - used automatically if installed)

What is new compared with solution.py (v1)
  * Adds ExtraTrees, XGBoost and CatBoost next to Logistic Regression (LR) and HistGradientBoosting (HGB).
  * Every optional model is smoke-tested first; if a library is missing or broken it is skipped.
  * Blend weights are chosen from repeated out-of-fold (OOF) predictions, NOT guessed.
  * No-regression guard: the new blend replaces the v1 blend (0.7 LR + 0.3 HGB) only if it is
    clearly better out-of-fold. Otherwise the proven v1 blend is kept.
  * Same safe pieces as v1: stratified repeated CV, smoothed-F1 threshold, top-k labelling,
    strict validation of predictions.csv.
Why the models are configured this way: the data is noisy (about 778 frauds) and the signal is additive,
so every tree model is deliberately SHALLOW and HEAVILY REGULARISED, and LR keeps a minimum weight.
"""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

warnings.filterwarnings("ignore")
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None

DATA = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
CV_SEEDS, FOLDS = (0, 1, 2), 5            # raise CV_SEEDS to (0,1,2,3,4) for a steadier estimate (slower)
FINAL_SEEDS = (0, 1, 2, 3, 4)             # seed-bagging for the final fit
LR_MIN_WEIGHT = 0.3                       # EDA showed LR is the strongest single model -> never let it vanish
MIN_PR_GAIN = 0.002                       # blend must beat v1 by this much PR-AUC (out-of-fold) to be adopted

tr = pd.read_csv(f"{DATA}/train.csv")
te = pd.read_csv(f"{DATA}/test.csv")
ss = pd.read_csv(f"{DATA}/sample_submission.csv")
y = tr["fraud"].values
NA_COLS = ["location_risk", "merchant_risk", "average_transaction_amount", "device_type"]


# ---------------------------------------------------------------- feature sets
def feats_lr(d):
    """Scorecard-style features for logistic regression (same as v1)."""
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
    for c in NA_COLS:
        f[c + "_na"] = d[c].isna().astype(int)
    return f


def feats_onehot(d):
    """One-hot table for HGB / XGBoost / ExtraTrees (same as v1's feats_gbm)."""
    d = d.copy()
    d["ratio"] = d.amount / d.average_transaction_amount
    d["log_amount"] = np.log1p(d.amount)
    d["night"] = d.transaction_hour.isin([0, 1, 2, 3, 4]).astype(int)
    for c in NA_COLS:
        d[c + "_na"] = d[c].isna().astype(int)
    d = d.drop(columns=["transaction_id", "fraud"], errors="ignore")
    return pd.get_dummies(d, columns=["transaction_type", "device_type"], dtype=int)


CAT_COLS = ["transaction_type", "device_type"]


def feats_cat(d):
    """CatBoost gets the two text columns as real categories (its main strength)."""
    num = ["amount", "transaction_hour", "new_device", "failed_attempts", "location_risk",
           "merchant_risk", "account_age_days", "previous_transactions",
           "average_transaction_amount", "transactions_last_1h", "international_transaction"]
    o = d[num].copy()
    o["ratio"] = d.amount / d.average_transaction_amount
    o["log_amount"] = np.log1p(d.amount)
    o["night"] = d.transaction_hour.isin([0, 1, 2, 3, 4]).astype(int)
    for c in NA_COLS:
        o[c + "_na"] = d[c].isna().astype(int)
    for c in CAT_COLS:
        o[c] = d[c].fillna("Missing").astype(str)
    return o


XL_tr, XL_te = feats_lr(tr), feats_lr(te)
XG_tr, XG_te = feats_onehot(tr), feats_onehot(te)
XG_te = XG_te.reindex(columns=XG_tr.columns, fill_value=0)
XC_tr, XC_te = feats_cat(tr), feats_cat(te)
FRAMES = {"lr": (XL_tr, XL_te), "oh": (XG_tr, XG_te), "cat": (XC_tr, XC_te)}


# ---------------------------------------------------------------- model recipes (all shallow + regularised)
def make_lr(seed):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.05, max_iter=4000))


def make_hgb(seed):
    return HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=400,
                                          l2_regularization=2.0, min_samples_leaf=60,
                                          random_state=seed)


def make_et(seed):
    return make_pipeline(SimpleImputer(strategy="median"),
                         ExtraTreesClassifier(n_estimators=500, min_samples_leaf=20, max_features=0.5,
                                              n_jobs=-1, random_state=seed))


def make_xgb(seed):
    return XGBClassifier(n_estimators=350, max_depth=2, learning_rate=0.03, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=5, reg_lambda=5.0,
                         tree_method="hist", eval_metric="logloss", n_jobs=-1,
                         random_state=seed, verbosity=0)


def make_cat(seed):
    return CatBoostClassifier(iterations=400, depth=3, learning_rate=0.03, l2_leaf_reg=10,
                              random_seed=seed, verbose=0, allow_writing_files=False,
                              thread_count=-1, cat_features=CAT_COLS)


CANDIDATES = {"LR": (make_lr, "lr"), "HGB": (make_hgb, "oh"), "ExtraTrees": (make_et, "oh")}
if XGBClassifier is not None:
    CANDIDATES["XGBoost"] = (make_xgb, "oh")
if CatBoostClassifier is not None:
    CANDIDATES["CatBoost"] = (make_cat, "cat")


def smoke_ok(name):
    """Fit a tiny model first so a broken install skips ONE model instead of crashing the run."""
    fac, key = CANDIDATES[name]
    Xtr = FRAMES[key][0]
    try:
        m = fac(0).fit(Xtr.iloc[:800], y[:800])
        p = m.predict_proba(Xtr.iloc[:50])[:, 1]
        return bool(np.isfinite(p).all())
    except Exception as e:
        print(f"  ! {name} disabled ({type(e).__name__}: {str(e)[:90]})")
        return False


MODELS = {n: v for n, v in CANDIDATES.items() if smoke_ok(n)}
names = list(MODELS)                       # LR is always first
print("Models in use:", ", ".join(names))
for opt, lib in [("XGBoost", XGBClassifier), ("CatBoost", CatBoostClassifier)]:
    if opt not in MODELS:
        print(f"  (not used: {opt} -> pip install {opt.lower()} to enable it)")

# ---------------------------------------------------------------- repeated out-of-fold predictions
oof = np.zeros((len(names), len(CV_SEEDS), len(tr)))
for si, s in enumerate(CV_SEEDS):
    for a, b in StratifiedKFold(FOLDS, shuffle=True, random_state=s).split(XL_tr, y):
        for mi, n in enumerate(names):
            fac, key = MODELS[n]
            Xtr = FRAMES[key][0]
            oof[mi, si, b] = fac(s).fit(Xtr.iloc[a], y[a]).predict_proba(Xtr.iloc[b])[:, 1]

Q_GRID = np.round(np.arange(0.06, 0.26, 0.005), 3)     # share of transactions we flag (calibration-free)


def f1_plateau(o):
    """o: (n_seeds, n_rows) scores. Picks the flag-rate q whose SMOOTHED F1 is highest.
    Working with 'flag the top q%' instead of raw probabilities makes every model comparable
    (tree models output compressed probabilities). Returns (smoothed F1, raw F1, q, mean score cut-off)."""
    curve = np.array([np.mean([f1_score(y, (x >= np.quantile(x, 1 - q)).astype(int)) for x in o])
                      for q in Q_GRID])
    sm = np.convolve(curve, np.ones(5) / 5, mode="same")
    sm[:2], sm[-2:] = -1, -1
    i = int(np.argmax(sm))
    q = float(Q_GRID[i])
    return sm[i], curve[i], q, float(np.mean([np.quantile(x, 1 - q) for x in o]))


def pr_auc(o):
    return float(np.mean([average_precision_score(y, x) for x in o]))


def roc(o):
    return float(np.mean([roc_auc_score(y, x) for x in o]))


print("\nSingle models (out-of-fold):")
print(f"  {'model':11s} {'ROC-AUC':>8s} {'PR-AUC':>7s} {'F1':>7s}")
for mi, n in enumerate(names):
    print(f"  {n:11s} {roc(oof[mi]):8.4f} {pr_auc(oof[mi]):7.4f} {f1_plateau(oof[mi])[1]:7.4f}")


# ---------------------------------------------------------------- blend weights (step 0.1, LR >= minimum)
def compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for i in range(total + 1):
        for rest in compositions(total - i, parts - 1):
            yield (i,) + rest


def blend(w):
    return np.tensordot(np.asarray(w, float), oof, axes=(0, 0))


base_w = np.zeros(len(names))
base_w[names.index("LR")] = 0.7
base_w[names.index("HGB")] = 0.3
base_pr = pr_auc(blend(base_w))
base_f1 = f1_plateau(blend(base_w))[0]

best_w, best_pr = base_w.copy(), base_pr
for comp in compositions(10, len(names)):
    w = np.array(comp) / 10.0
    if w[0] < LR_MIN_WEIGHT - 1e-9:
        continue
    p = pr_auc(blend(w))
    if p > best_pr + 1e-12:
        best_pr, best_w = p, w

cand_f1 = f1_plateau(blend(best_w))[0]
adopt = (best_pr >= base_pr + MIN_PR_GAIN) and (cand_f1 >= base_f1)
W = best_w if adopt else base_w
fmt = lambda w: " + ".join(f"{x:.1f} {n}" for x, n in zip(w, names) if x > 0)
print(f"\nv1 blend ({fmt(base_w)}): PR-AUC {base_pr:.4f}, F1 {base_f1:.4f}")
print(f"best searched blend ({fmt(best_w)}): PR-AUC {best_pr:.4f}, F1 {cand_f1:.4f}")
print("DECISION:", "adopt the new blend" if adopt else
      "keep the proven v1 blend (new models did not clearly help out-of-fold)")

# ---------------------------------------------------------------- threshold on the chosen blend
oof_final = blend(W)
sm_f1, raw_f1, flag_rate, THR = f1_plateau(oof_final)
cuts = [np.quantile(x, 1 - flag_rate) for x in oof_final]
prec = np.mean([((x >= c) & (y == 1)).sum() / max((x >= c).sum(), 1) for x, c in zip(oof_final, cuts)])
rec = np.mean([((x >= c) & (y == 1)).sum() / y.sum() for x, c in zip(oof_final, cuts)])
print(f"\nFinal blend: ROC-AUC {roc(oof_final):.4f} | PR-AUC {pr_auc(oof_final):.4f}")
print(f"flag top {flag_rate:.1%} of transactions (score cut-off ~{THR:.3f}) | OOF F1 {raw_f1:.4f} "
      f"(smoothed {sm_f1:.4f}) | precision {prec:.3f} recall {rec:.3f}")

# ---------------------------------------------------------------- final fit (seed-bagged) + predict
scores = np.zeros(len(te))
for mi, n in enumerate(names):
    if W[mi] <= 0:
        continue
    fac, key = MODELS[n]
    Xtr, Xte = FRAMES[key]
    p = np.mean([fac(s).fit(Xtr, y).predict_proba(Xte)[:, 1] for s in FINAL_SEEDS], axis=0)
    scores += W[mi] * p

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
