import os
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
base_dir = BASE_DIR
data_dir = os.path.join(base_dir, "data")
charts_dir = os.path.join(base_dir, "charts")
os.makedirs(charts_dir, exist_ok=True)

# I load the raw UCR Wafer train and test files without touching the originals
train_raw = np.loadtxt(os.path.join(data_dir, "Wafer_TRAIN.txt"))
test_raw = np.loadtxt(os.path.join(data_dir, "Wafer_TEST.txt"))

# In UCR Wafer, -1 is abnormal and 1 is normal, so I map abnormal to 1 and normal to 0
y_train = (train_raw[:, 0] == -1.0).astype(int)
X_train = train_raw[:, 1:]
y_test = (test_raw[:, 0] == -1.0).astype(int)
X_test = test_raw[:, 1:]

n_train, n_steps = X_train.shape
n_test = X_test.shape[0]
n_total = n_train + n_test

# Stage 1: Data radiography and quality audit
all_X = np.vstack([X_train, X_test])
y_all = np.concatenate([y_train, y_test])
unique_rows = np.unique(all_X, axis=0).shape[0]
extreme_mask = (np.abs(all_X) > 5.0).any(axis=1)
extreme_rows = int(extreme_mask.sum())
non_extreme_rows = int((~extreme_mask).sum())
extreme_abnormal = int(y_all[extreme_mask].sum())
non_extreme_abnormal = int(y_all[~extreme_mask].sum())

# I check train vs test distribution drift per time step using the KS test
ks_stats = []
ks_pvals = []
for t in range(n_steps):
    st, pv = ks_2samp(X_train[:, t], X_test[:, t])
    ks_stats.append(float(st))
    ks_pvals.append(float(pv))
ks_stats = np.array(ks_stats)
ks_pvals = np.array(ks_pvals)

# I measure Normal vs Abnormal separation per time step on train only (no leakage)
sep_ks = []
for t in range(n_steps):
    st, _ = ks_2samp(X_train[y_train == 0, t], X_train[y_train == 1, t])
    sep_ks.append(float(st))
sep_ks = np.array(sep_ks)

audit = {
    "n_train": int(n_train),
    "n_test": int(n_test),
    "n_total": int(n_total),
    "n_steps": int(n_steps),
    "train_abnormal": int(y_train.sum()),
    "train_normal": int((y_train == 0).sum()),
    "train_abnormal_pct": round(float(y_train.mean() * 100), 2),
    "test_abnormal": int(y_test.sum()),
    "test_normal": int((y_test == 0).sum()),
    "test_abnormal_pct": round(float(y_test.mean() * 100), 2),
    "total_abnormal": int(y_train.sum() + y_test.sum()),
    "total_abnormal_pct": round(float((y_train.sum() + y_test.sum()) / n_total * 100), 2),
    "missing_values": int(np.isnan(all_X).sum()),
    "infinite_values": int(np.isinf(all_X).sum()),
    "unique_waveforms": int(unique_rows),
    "duplicate_waveforms": int(n_total - unique_rows),
    "value_min": round(float(all_X.min()), 4),
    "value_max": round(float(all_X.max()), 4),
    "extreme_gt5_waveforms": extreme_rows,
    "extreme_gt5_abnormal": extreme_abnormal,
    "extreme_gt5_abnormal_pct": round(float(extreme_abnormal / extreme_rows * 100), 2) if extreme_rows else 0.0,
    "non_extreme_waveforms": non_extreme_rows,
    "non_extreme_abnormal": non_extreme_abnormal,
    "non_extreme_abnormal_pct": round(float(non_extreme_abnormal / non_extreme_rows * 100), 2) if non_extreme_rows else 0.0,
    "train_test_ks_median": round(float(np.median(ks_stats)), 4),
    "train_test_ks_max": round(float(np.max(ks_stats)), 4),
    "train_test_ks_p_lt_001": int((ks_pvals < 0.01).sum()),
    "top_sep_step": int(np.argmax(sep_ks)),
    "top_sep_ks": round(float(np.max(sep_ks)), 4),
}

def make_prefix_features(X, k):
    # I build compact summary features from the first k steps plus the raw prefix
    sub = X[:, :k]
    diffs = np.diff(sub, axis=1) if k > 1 else np.zeros((X.shape[0], 1))
    feats = np.column_stack([
        sub,
        sub.mean(axis=1),
        sub.std(axis=1),
        sub.min(axis=1),
        sub.max(axis=1),
        np.quantile(sub, 0.25, axis=1),
        np.quantile(sub, 0.50, axis=1),
        np.quantile(sub, 0.75, axis=1),
        sub[:, -1] - sub[:, 0],
        np.mean(sub ** 2, axis=1),
        np.max(np.abs(diffs), axis=1),
        np.mean(np.abs(diffs), axis=1),
        np.argmax(sub, axis=1) / float(k),
        np.argmin(sub, axis=1) / float(k),
    ])
    return feats

def eval_scores(y_true, scores, threshold):
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = f1_score(y_true, preds, zero_division=0)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "recall": round(float(rec), 4),
        "escape_rate": round(float(1.0 - rec), 4),
        "fpr": round(float(fpr), 4),
        "precision": round(float(prec), 4),
        "f1": round(float(f1), 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }

def pick_cv_target96_threshold(y_true, scores, target_recall=0.96):
    # Highest train-CV threshold that still keeps out-of-fold recall at or above 0.96.
    # This is a CV operating point, not a guarantee that holdout recall stays at 96%.
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    s_sorted = scores[order]
    cum_tp = np.cumsum(y_sorted)
    total_pos = y_true.sum()
    recalls = cum_tp / total_pos
    idx = np.where(recalls >= target_recall)[0]
    if len(idx) == 0:
        return 0.5
    return float(s_sorted[idx[0]])

def wilson_ci(successes, n, z=1.96):
    # 95% Wilson score interval for a binomial proportion
    if n <= 0:
        return 0.0, 0.0
    p = successes / float(n)
    z2 = z * z
    den = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / den
    margin = z * np.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n))) / den
    return max(0.0, center - margin), min(1.0, center + margin)

# Stage 2: Full-sequence (152 steps) model comparison
X_tr_full = make_prefix_features(X_train, n_steps)
X_te_full = make_prefix_features(X_test, n_steps)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models_spec = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=42))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=250, max_depth=6, learning_rate=0.06,
        min_samples_leaf=10, class_weight="balanced", random_state=42
    ),
}

model_results = {}
trained_models = {}
cv_probs = {}
test_probs = {}

for name, mdl in models_spec.items():
    oof = cross_val_predict(mdl, X_tr_full, y_train, cv=cv, method="predict_proba")[:, 1]
    mdl.fit(X_tr_full, y_train)
    te_p = mdl.predict_proba(X_te_full)[:, 1]
    cv_probs[name] = oof
    test_probs[name] = te_p
    trained_models[name] = mdl
    thr_96 = pick_cv_target96_threshold(y_train, oof, target_recall=0.96)
    res_cv = eval_scores(y_train, oof, 0.5)
    res_te_def = eval_scores(y_test, te_p, 0.5)
    res_te_cv96 = eval_scores(y_test, te_p, thr_96)
    model_results[name] = {
        "type": "Supervised",
        "cv_roc_auc": res_cv["roc_auc"],
        "cv_pr_auc": res_cv["pr_auc"],
        "test_default": res_te_def,
        "test_recall_at_cv96_thr": res_te_cv96,
        "cv_target96_threshold": round(thr_96, 4),
    }

# Unsupervised anomaly detectors trained ONLY on normal train waveforms
scaler_u = StandardScaler()
X_tr_norm = scaler_u.fit_transform(X_train[y_train == 0])
X_tr_all_u = scaler_u.transform(X_train)
X_te_all_u = scaler_u.transform(X_test)

# PCA reconstruction error
pca = PCA(n_components=0.95, random_state=42)
pca.fit(X_tr_norm)
tr_rec = pca.inverse_transform(pca.transform(X_tr_all_u))
te_rec = pca.inverse_transform(pca.transform(X_te_all_u))
pca_tr_err = np.mean((X_tr_all_u - tr_rec) ** 2, axis=1)
pca_te_err = np.mean((X_te_all_u - te_rec) ** 2, axis=1)
pca_thr = float(np.quantile(pca_tr_err[y_train == 0], 0.95))
model_results["PCA Reconstruction (Unsupervised)"] = {
    "type": "Unsupervised",
    "n_components": int(pca.n_components_),
    "train_roc_auc": round(float(roc_auc_score(y_train, pca_tr_err)), 4),
    "train_pr_auc": round(float(average_precision_score(y_train, pca_tr_err)), 4),
    "test_default": eval_scores(y_test, pca_te_err, pca_thr),
}

# Isolation Forest trained on normal train waveforms
iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=42, n_jobs=-1)
iso.fit(X_tr_norm)
iso_tr_score = -iso.decision_function(X_tr_all_u)
iso_te_score = -iso.decision_function(X_te_all_u)
iso_thr = float(np.quantile(iso_tr_score[y_train == 0], 0.95))
model_results["Isolation Forest (Unsupervised)"] = {
    "type": "Unsupervised",
    "train_roc_auc": round(float(roc_auc_score(y_train, iso_tr_score)), 4),
    "train_pr_auc": round(float(average_precision_score(y_train, iso_tr_score)), 4),
    "test_default": eval_scores(y_test, iso_te_score, iso_thr),
}

# Stage 3: Test-time truncation study across 10% to 100% of the 152 time steps
pct_grid = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
trunc_rows = []
prefix_models = {}
prefix_test_probs = {}
prefix_cv_probs = {}

for pct in pct_grid:
    k = max(5, int(round(n_steps * pct / 100.0)))
    X_tr_k = make_prefix_features(X_train, k)
    X_te_k = make_prefix_features(X_test, k)
    rf_k = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    oof_k = cross_val_predict(rf_k, X_tr_k, y_train, cv=cv, method="predict_proba")[:, 1]
    rf_k.fit(X_tr_k, y_train)
    te_k = rf_k.predict_proba(X_te_k)[:, 1]
    thr_k = pick_cv_target96_threshold(y_train, oof_k, target_recall=0.96)
    ev_def = eval_scores(y_test, te_k, 0.5)
    ev_cv96 = eval_scores(y_test, te_k, thr_k)
    prefix_models[pct] = rf_k
    prefix_test_probs[pct] = te_k
    prefix_cv_probs[pct] = oof_k
    trunc_rows.append({
        "pct": pct,
        "steps": k,
        "time_saved_pct": 100 - pct,
        "cv_roc_auc": round(float(roc_auc_score(y_train, oof_k)), 4),
        "cv_pr_auc": round(float(average_precision_score(y_train, oof_k)), 4),
        "test_roc_auc": ev_def["roc_auc"],
        "test_pr_auc": ev_def["pr_auc"],
        "test_recall_default": ev_def["recall"],
        "test_fpr_default": ev_def["fpr"],
        "test_f1_default": ev_def["f1"],
        "test_recall_at_cv96_thr": ev_cv96["recall"],
        "test_escape_at_cv96_thr": ev_cv96["escape_rate"],
        "test_fpr_at_cv96_thr": ev_cv96["fpr"],
        "cv_target96_threshold": round(thr_k, 4),
    })

# Stage 4: Two-stage adaptive early-exit ATE policy
full_te_p = test_probs["Random Forest"]
full_thr = 0.5

adaptive_policies = []
policy_specs = [
    ("Conservative (50% prefix, tight band)", 50, 0.08, 0.85),
    ("Balanced (40% prefix, medium band)", 40, 0.12, 0.80),
    ("Aggressive (30% prefix, wider exit)", 30, 0.15, 0.75),
    ("Ultra-Fast (20% prefix, tight band)", 20, 0.08, 0.85),
]
for label, pct, t_low, t_high in policy_specs:
    k = int(round(n_steps * pct / 100.0))
    p1 = prefix_test_probs[pct]
    early_pass = p1 < t_low
    early_fail = p1 > t_high
    uncertain = ~(early_pass | early_fail)
    final_pred = np.zeros(n_test, dtype=int)
    final_pred[early_fail] = 1
    final_pred[uncertain] = (full_te_p[uncertain] >= full_thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, final_pred).ravel()
    rec = tp / (tp + fn)
    fpr = fp / (fp + tn)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = f1_score(y_test, final_pred)
    avg_steps = (early_pass.sum() + early_fail.sum()) * k + uncertain.sum() * n_steps
    avg_steps = avg_steps / float(n_test)
    time_saved_pct = (1.0 - avg_steps / float(n_steps)) * 100.0
    n_abnormal = int(y_test.sum())
    rec_lo, rec_hi = wilson_ci(int(tp), n_abnormal)
    adaptive_policies.append({
        "policy": label,
        "prefix_pct": pct,
        "prefix_steps": k,
        "t_low": t_low,
        "t_high": t_high,
        "early_pass_pct": round(float(early_pass.mean() * 100), 2),
        "early_fail_pct": round(float(early_fail.mean() * 100), 2),
        "full_test_pct": round(float(uncertain.mean() * 100), 2),
        "avg_steps": round(float(avg_steps), 2),
        "time_saved_pct": round(float(time_saved_pct), 2),
        "recall": round(float(rec), 4),
        "recall_wilson_95_low": round(float(rec_lo), 4),
        "recall_wilson_95_high": round(float(rec_hi), 4),
        "recall_wilson_95_low_pct": round(float(rec_lo * 100), 2),
        "recall_wilson_95_high_pct": round(float(rec_hi * 100), 2),
        "escape_rate_pct": round(float((1.0 - rec) * 100), 2),
        "fpr_pct": round(float(fpr * 100), 2),
        "precision": round(float(prec), 4),
        "f1": round(float(f1), 4),
        "fn": int(fn),
        "fp": int(fp),
        "tp": int(tp),
        "n_abnormal": n_abnormal,
    })

# Stage 5: Stress tests (20-seed stability + calibration + segment importance)
rng = np.random.default_rng(42)
boot_aucs = []
boot_recalls = []
X_tr_40 = make_prefix_features(X_train, int(round(n_steps * 0.40)))
X_te_40 = make_prefix_features(X_test, int(round(n_steps * 0.40)))
for seed in range(20):
    sub_idx = rng.choice(n_train, size=int(0.8 * n_train), replace=False)
    rf_s = RandomForestClassifier(
        n_estimators=200, max_depth=14, min_samples_leaf=2,
        class_weight="balanced", random_state=seed, n_jobs=-1
    )
    rf_s.fit(X_tr_40[sub_idx], y_train[sub_idx])
    p_s = rf_s.predict_proba(X_te_40)[:, 1]
    boot_aucs.append(float(roc_auc_score(y_test, p_s)))
    boot_recalls.append(float(recall_score(y_test, (p_s >= 0.5).astype(int))))

cal_tiers = []
edges = [0.0, 0.1, 0.3, 0.5, 0.8, 1.01]
for i in range(len(edges) - 1):
    m = (full_te_p >= edges[i]) & (full_te_p < edges[i + 1])
    if m.sum() > 0:
        cal_tiers.append({
            "tier": f"{edges[i]:.1f}-{min(edges[i+1],1.0):.1f}",
            "count": int(m.sum()),
            "mean_score": round(float(full_te_p[m].mean()), 4),
            "actual_abnormal_rate": round(float(y_test[m].mean()), 4),
        })

seg_bounds = [(0, 30), (30, 60), (60, 90), (90, 120), (120, 152)]
segment_stats = []
for a, b in seg_bounds:
    segment_stats.append({
        "segment": f"t{a}-t{b-1}",
        "mean_sep_ks": round(float(sep_ks[a:b].mean()), 4),
        "max_sep_ks": round(float(sep_ks[a:b].max()), 4),
        "train_test_drift_ks": round(float(ks_stats[a:b].mean()), 4),
    })

stress_tests = {
    "stability_20_seeds_40pct": {
        "auc_mean": round(float(np.mean(boot_aucs)), 4),
        "auc_std": round(float(np.std(boot_aucs)), 4),
        "auc_min": round(float(np.min(boot_aucs)), 4),
        "auc_max": round(float(np.max(boot_aucs)), 4),
        "recall_mean": round(float(np.mean(boot_recalls)), 4),
        "recall_std": round(float(np.std(boot_recalls)), 4),
        "recall_min": round(float(np.min(boot_recalls)), 4),
        "recall_max": round(float(np.max(boot_recalls)), 4),
    },
    "calibration_tiers": cal_tiers,
    "segment_stats": segment_stats,
}

# Stage 6: Illustrative ATE Economics per 10M dies/year
bal_policy = [p for p in adaptive_policies if p["prefix_pct"] == 40][0]
saved_frac = bal_policy["time_saved_pct"] / 100.0
dies_per_year = 10_000_000
hours_per_tester_year = 7000.0

econ_grid = []
for base_sec in [2.0, 4.0, 6.0]:
    for cost_per_sec in [0.04, 0.06, 0.08]:
        sec_saved_per_die = base_sec * saved_frac
        hours_saved = (dies_per_year * sec_saved_per_die) / 3600.0
        annual_savings_usd = dies_per_year * sec_saved_per_die * cost_per_sec
        testers_freed = hours_saved / hours_per_tester_year
        econ_grid.append({
            "base_sec_per_die": base_sec,
            "cost_per_sec_usd": cost_per_sec,
            "sec_saved_per_die": round(sec_saved_per_die, 3),
            "tester_hours_saved": round(hours_saved, 1),
            "annual_savings_usd": round(annual_savings_usd, 0),
            "testers_freed": round(testers_freed, 2),
        })

summary = {
    "audit": audit,
    "model_results": model_results,
    "truncation": trunc_rows,
    "adaptive_policies": adaptive_policies,
    "stress_tests": stress_tests,
    "ate_economics_illustrative": {
        "policy_used": bal_policy["policy"],
        "time_saved_pct": bal_policy["time_saved_pct"],
        "dies_per_year": dies_per_year,
        "hours_per_tester_year": hours_per_tester_year,
        "grid": econ_grid,
    },
}

with open(os.path.join(base_dir, "metrics_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("AUDIT:", json.dumps(audit))
print("\nMODELS (Full 152 steps):")
for k, v in model_results.items():
    print(f"  {k}: test_ROC={v['test_default']['roc_auc']} test_PR={v['test_default']['pr_auc']} rec={v['test_default']['recall']} fpr={v['test_default']['fpr']}")
print("\nTRUNCATION:")
for r in trunc_rows:
    print(f"  {r['pct']:3d}% ({r['steps']:3d} steps): test_ROC={r['test_roc_auc']} test_PR={r['test_pr_auc']} rec_def={r['test_recall_default']} rec_cv96={r['test_recall_at_cv96_thr']} fpr_cv96={r['test_fpr_at_cv96_thr']}")
print("\nADAPTIVE EARLY-EXIT POLICIES:")
for p in adaptive_policies:
    print(f"  {p['policy']}: time_saved={p['time_saved_pct']}% recall={p['recall']} wilson95=[{p['recall_wilson_95_low_pct']}-{p['recall_wilson_95_high_pct']}] escape={p['escape_rate_pct']}% fpr={p['fpr_pct']}% full_test={p['full_test_pct']}%")
print("\nSTABILITY (20 seeds, 40% prefix):", json.dumps(stress_tests["stability_20_seeds_40pct"]))
print("\nCALIBRATION:", json.dumps(cal_tiers))
print("\nSEGMENTS:", json.dumps(segment_stats))
print("\nECON BASE (4s, $0.06/s):", json.dumps([g for g in econ_grid if g["base_sec_per_die"]==4.0 and g["cost_per_sec_usd"]==0.06][0]))

# Strict blue-only BI palette, 300 DPI charts
NAVY = "#0F2944"
BLUE = "#0078D4"
MID_BLUE = "#005A9E"
CYAN = "#3BBBD0"
SLATE = "#4B6070"
LIGHT_BLUE = "#CFE6F7"
BG = "#FFFFFF"
GRID = "#DCE4EC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#C7D3DF",
    "axes.linewidth": 0.8,
    "axes.facecolor": BG,
    "figure.facecolor": BG,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "text.color": NAVY,
})

# CHART 1: Normal vs Abnormal Waveform Profiles & Separation Window
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 4.8), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True)
steps = np.arange(n_steps)
norm_med = np.median(X_train[y_train == 0], axis=0)
norm_q25 = np.quantile(X_train[y_train == 0], 0.25, axis=0)
norm_q75 = np.quantile(X_train[y_train == 0], 0.75, axis=0)
abn_med = np.median(X_train[y_train == 1], axis=0)
abn_q25 = np.quantile(X_train[y_train == 1], 0.25, axis=0)
abn_q75 = np.quantile(X_train[y_train == 1], 0.75, axis=0)

ax1.fill_between(steps, norm_q25, norm_q75, color=LIGHT_BLUE, alpha=0.55, label="Normal IQR (25th-75th)")
ax1.plot(steps, norm_med, color=BLUE, lw=2.0, label="Normal median (n=903)")
ax1.fill_between(steps, abn_q25, abn_q75, color=NAVY, alpha=0.18, label="Abnormal IQR (25th-75th)")
ax1.plot(steps, abn_med, color=NAVY, lw=2.2, ls="--", label="Abnormal median (n=97)")
ax1.axvline(61, color=CYAN, lw=1.4, ls=":", label="40% early-exit cutoff (step 61)")
ax1.set_ylabel("Normalized Sensor Value", fontsize=9.5, fontweight="bold", color=NAVY)
ax1.set_title("Abnormal Wafer Sensor Traces Diverge Early in the Test Sequence", fontsize=11.5, fontweight="bold", color=NAVY, pad=10, loc="left")
ax1.grid(axis="y", color=GRID, lw=0.7)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8, loc="upper right", ncol=2)

ax2.fill_between(steps, 0, sep_ks, color=CYAN, alpha=0.35)
ax2.plot(steps, sep_ks, color=MID_BLUE, lw=1.8)
ax2.axvline(61, color=CYAN, lw=1.4, ls=":")
ax2.set_ylabel("KS Separation", fontsize=9, fontweight="bold", color=NAVY)
ax2.set_xlabel("Inline Test Sequence Time Step (t0 to t151)", fontsize=9.5, fontweight="bold", color=NAVY)
ax2.set_ylim(0, max(sep_ks) * 1.22)
ax2.grid(axis="y", color=GRID, lw=0.7)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
top_t = int(np.argmax(sep_ks))
ax2.annotate(f"Peak signal at t{top_t} (KS={sep_ks[top_t]:.2f})", xy=(top_t, sep_ks[top_t]),
             xytext=(min(top_t + 16, 98), sep_ks[top_t] * 0.88),
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), fontsize=8.2, fontweight="bold", color=NAVY)
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart1_waveform_profiles.png"), dpi=300)
plt.close()

# CHART 2: Test-Time Truncation Curve (10% to 100%)
fig, ax = plt.subplots(figsize=(8.0, 4.4))
pcts = [r["pct"] for r in trunc_rows]
rocs = [r["test_roc_auc"] for r in trunc_rows]
prs = [r["test_pr_auc"] for r in trunc_rows]
recs = [r["test_recall_default"] for r in trunc_rows]

ax.plot(pcts, rocs, marker="o", lw=2.3, color=NAVY, label="Holdout ROC-AUC (n=6,164)")
ax.plot(pcts, prs, marker="s", lw=2.2, color=BLUE, label="Holdout PR-AUC (n=6,164)")
ax.plot(pcts, recs, marker="^", lw=2.0, ls="--", color=CYAN, label="Abnormal Recall (threshold 0.50)")
ax.axvline(40, color=MID_BLUE, lw=1.3, ls=":")
ax.axvspan(30, 50, color=LIGHT_BLUE, alpha=0.28)
ax.text(41.5, min(recs) + 0.015, "40% prefix zone\n(60% raw time cut)", fontsize=8.3, color=MID_BLUE, fontweight="bold")

for p_mark in [20, 40, 100]:
    r_m = [r for r in trunc_rows if r["pct"] == p_mark][0]
    ax.annotate(f"{r_m['test_roc_auc']:.3f}", (p_mark, r_m["test_roc_auc"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold", color=NAVY)
    ax.annotate(f"{r_m['test_pr_auc']:.3f}", (p_mark, r_m["test_pr_auc"]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, fontweight="bold", color=BLUE)

ax.set_xlabel("Share of Test Sequence Measured (%)", fontsize=9.5, fontweight="bold", color=NAVY)
ax.set_ylabel("Holdout Test Score", fontsize=9.5, fontweight="bold", color=NAVY)
ax.set_title("Random Forest Retains Near-Peak Accuracy Using Only 40% of Test Steps", fontsize=11.2, fontweight="bold", color=NAVY, loc="left", pad=10)
ax.set_xticks(pcts)
ax.set_xticklabels([f"{p}%" for p in pcts])
ax.set_ylim(max(0.65, min(min(prs), min(recs)) - 0.06), 1.03)
ax.grid(True, color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.3, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart2_truncation_tradeoff.png"), dpi=300)
plt.close()

# CHART 3: Two-Stage Adaptive Early-Exit ATE Policies
fig, ax1 = plt.subplots(figsize=(8.0, 4.4))
p_labels = ["Conservative\n(50% prefix)", "Balanced\n(40% prefix)", "Aggressive\n(30% prefix)", "Ultra-Fast\n(20% prefix)"]
t_saved = [p["time_saved_pct"] for p in adaptive_policies]
rec_pct = [p["recall"] * 100 for p in adaptive_policies]
full_pct = [p["full_test_pct"] for p in adaptive_policies]

x = np.arange(len(p_labels))
w = 0.36
b1 = ax1.bar(x - w/2, t_saved, width=w, color=BLUE, label="Avg ATE Test Time Saved (%)")
b2 = ax1.bar(x + w/2, full_pct, width=w, color=LIGHT_BLUE, edgecolor=MID_BLUE, lw=0.8, label="Traces Escalated to Full Test (%)")

for bar in b1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
for bar in b2:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, color=MID_BLUE)

ax1.set_ylabel("Share of Test Time / Volume (%)", fontsize=9.5, fontweight="bold", color=NAVY)
ax1.set_ylim(0, 92)
ax1.set_xticks(x)
ax1.set_xticklabels(p_labels, fontsize=8.8)
ax1.grid(axis="y", color=GRID, lw=0.7)
ax1.spines["top"].set_visible(False)

ax2 = ax1.twinx()
ax2.plot(x, rec_pct, color=NAVY, marker="D", ms=6.5, lw=2.2, label="Abnormal Recall (%)")
for xi, rv in zip(x, rec_pct):
    ax2.annotate(f"{rv:.1f}%", (xi, rv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=NAVY)
ax2.set_ylabel("Abnormal Defect Recall (%)", fontsize=9.5, fontweight="bold", color=NAVY)
ax2.set_ylim(88, 102)
ax2.spines["top"].set_visible(False)

ax1.set_title("Two-Stage Adaptive Early-Exit Cuts ATE Time While Keeping High Recall", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=12)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8, loc="upper left", ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart3_adaptive_early_exit.png"), dpi=300)
plt.close()

# CHART 4: Supervised vs Unsupervised Model Comparison on 6,164 Holdout Waveforms
fig, ax = plt.subplots(figsize=(8.0, 4.3))
m_names = list(model_results.keys())
short_names = [
    "Logistic Regression\n(Supervised)",
    "Random Forest\n(Supervised)",
    "HistGradientBoosting\n(Supervised)",
    "PCA Reconstruction\n(Unsupervised)",
    "Isolation Forest\n(Unsupervised)",
]
m_rocs = [model_results[m]["test_default"]["roc_auc"] for m in m_names]
m_prs = [model_results[m]["test_default"]["pr_auc"] for m in m_names]

y_pos = np.arange(len(short_names))
h_bar = 0.35
bars_roc = ax.barh(y_pos - h_bar/2, m_rocs, height=h_bar, color=NAVY, label="Holdout ROC-AUC")
bars_pr = ax.barh(y_pos + h_bar/2, m_prs, height=h_bar, color=CYAN, label="Holdout PR-AUC")

for b in bars_roc:
    w_v = b.get_width()
    ax.text(w_v + 0.012, b.get_y() + b.get_height()/2, f"{w_v:.3f}", va="center", fontsize=8.3, fontweight="bold", color=NAVY)
for b in bars_pr:
    w_v = b.get_width()
    ax.text(w_v + 0.012, b.get_y() + b.get_height()/2, f"{w_v:.3f}", va="center", fontsize=8.3, fontweight="bold", color=MID_BLUE)

ax.set_yticks(y_pos)
ax.set_yticklabels(short_names, fontsize=8.8)
ax.invert_yaxis()
ax.set_xlim(0, 1.13)
ax.set_xlabel("Holdout Test Score (n = 6,164 unseen waveforms)", fontsize=9.5, fontweight="bold", color=NAVY)
ax.set_title("Supervised Models Lead; Unsupervised Models Recover Labeled Faults", fontsize=10.6, fontweight="bold", color=NAVY, loc="left", pad=10)
ax.grid(axis="x", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.5, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart4_model_comparison.png"), dpi=300)
plt.close()

# CHART 5: Illustrative ATE Test-Floor Economics Sensitivity (10M SoC Dies / Year)
fig, ax = plt.subplots(figsize=(7.8, 4.2))
base_secs = [2.0, 4.0, 6.0]
cost_rates = [0.04, 0.06, 0.08]
x = np.arange(len(base_secs))
w = 0.24
colors_e = [LIGHT_BLUE, BLUE, NAVY]

for i, cr in enumerate(cost_rates):
    vals_k = [
        [g["annual_savings_usd"] / 1000.0 for g in econ_grid if g["base_sec_per_die"] == bs and g["cost_per_sec_usd"] == cr][0]
        for bs in base_secs
    ]
    bars = ax.bar(x + (i - 1) * w, vals_k, width=w, color=colors_e[i], edgecolor=MID_BLUE if i == 0 else "none",
                  label="ATE rate $" + f"{cr:.2f}/sec ($" + f"{int(cr*3600)}/hr)")
    for b in bars:
        hv = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, hv + 45, "$" + f"{hv:,.0f}K", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)

ax.set_xticks(x)
ax.set_xticklabels([f"{bs:.0f} sec/die\nbaseline" for bs in base_secs], fontsize=9)
ax.set_ylabel("Annual ATE Cost Avoided ($ Thousands)", fontsize=9.5, fontweight="bold", color=NAVY)
ax.set_title(f"Illustrative ATE Savings per 10M Dies/Yr ({bal_policy['time_saved_pct']:.1f}% Adaptive Time Cut)", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)
ax.set_ylim(0, max(g["annual_savings_usd"] / 1000.0 for g in econ_grid) * 1.18)
ax.grid(axis="y", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.3, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart5_ate_economics.png"), dpi=300)
plt.close()

print("\nALL 5 CHARTS SAVED SUCCESSFULLY")
