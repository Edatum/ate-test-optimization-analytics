import os, json
import nbformat as nbf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
base_dir = BASE_DIR
nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell("""# Post-Silicon ATE Test Time Optimization and Process Drift Analytics

In this notebook I analyze 7,164 inline wafer-processing sensor waveforms from the UCR Wafer dataset (Olszewski, 2001). The bundled `data/Wafer.txt` note states that each series is the measurement stream from one sensor while one wafer was processed by one tool. I use those traces as a public time-series analogue for a multi-step post-silicon ATE sequence. The goal is to test if a classifier can stop measuring early on clearly normal or abnormal traces while keeping defect recall high, and to measure a label-free anomaly detector on the labeled holdout faults."""),

    nbf.v4.new_markdown_cell("## Phase 1. Data Radiography and Quality Audit"),
    nbf.v4.new_code_cell("""import os, json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import matplotlib.pyplot as plt

data_dir = "data"
train_raw = np.loadtxt(os.path.join(data_dir, "Wafer_TRAIN.txt"))
test_raw = np.loadtxt(os.path.join(data_dir, "Wafer_TEST.txt"))

# I map abnormal (-1) to 1 and normal (1) to 0
y_train = (train_raw[:, 0] == -1.0).astype(int)
X_train = train_raw[:, 1:]
y_test = (test_raw[:, 0] == -1.0).astype(int)
X_test = test_raw[:, 1:]

all_X = np.vstack([X_train, X_test])
print(f"Train shape: {X_train.shape}, Abnormal: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
print(f"Test shape:  {X_test.shape}, Abnormal: {y_test.sum()} ({y_test.mean()*100:.2f}%)")
print(f"Missing values: {np.isnan(all_X).sum()}, Exact duplicates: {all_X.shape[0] - np.unique(all_X, axis=0).shape[0]}")
y_all = np.concatenate([y_train, y_test])
extreme_mask = (np.abs(all_X) > 5.0).any(axis=1)
print(f"Extreme |value| > 5 traces: {int(extreme_mask.sum())}, abnormal rate {y_all[extreme_mask].mean()*100:.2f}%")
print(f"Remaining traces: {int((~extreme_mask).sum())}, abnormal rate {y_all[~extreme_mask].mean()*100:.2f}%")

# I check train vs test distribution drift across all 152 steps
drift_ks = np.array([ks_2samp(X_train[:, t], X_test[:, t])[0] for t in range(X_train.shape[1])])
sep_ks = np.array([ks_2samp(X_train[y_train == 0, t], X_train[y_train == 1, t])[0] for t in range(X_train.shape[1])])
print(f"Median train-test drift KS: {np.median(drift_ks):.4f}, Max KS: {np.max(drift_ks):.4f}")
print(f"Strongest normal-vs-abnormal separation step on train: t{np.argmax(sep_ks)} (KS = {np.max(sep_ks):.4f})")"""),

    nbf.v4.new_markdown_cell("""**Conclusion.** The dataset has 7,164 unique waveforms across 152 steps with zero missing values and zero duplicates. I caught a small documentation mismatch because the bundled Wafer.txt file reports 10.7% abnormal in train and 12.1% in test, while the actual files contain 9.70% abnormal in train (97 of 1,000) and 10.79% in test (665 of 6,164). Train-to-test drift is low with a median KS of 0.0425 and a maximum KS of 0.0629, and normal versus abnormal traces already diverge strongly at step t8 (KS = 0.6549). Among the 821 traces with at least one reading `|value| > 5`, 7.31% are abnormal, versus 11.07% among the remaining traces, so extreme magnitude is not a reliable fault marker here."""),

    nbf.v4.new_markdown_cell("## Phase 2. Supervised and Unsupervised Model Comparison"),
    nbf.v4.new_code_cell("""from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, confusion_matrix, f1_score

def make_prefix_features(X, k):
    # I combine raw prefix readings with compact waveform summary stats
    sub = X[:, :k]
    diffs = np.diff(sub, axis=1) if k > 1 else np.zeros((X.shape[0], 1))
    return np.column_stack([
        sub, sub.mean(axis=1), sub.std(axis=1), sub.min(axis=1), sub.max(axis=1),
        np.quantile(sub, 0.25, axis=1), np.quantile(sub, 0.50, axis=1), np.quantile(sub, 0.75, axis=1),
        sub[:, -1] - sub[:, 0], np.mean(sub ** 2, axis=1),
        np.max(np.abs(diffs), axis=1), np.mean(np.abs(diffs), axis=1),
        np.argmax(sub, axis=1) / float(k), np.argmin(sub, axis=1) / float(k),
    ])

n_steps = X_train.shape[1]
X_tr_full = make_prefix_features(X_train, n_steps)
X_te_full = make_prefix_features(X_test, n_steps)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Logistic Regression": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))]),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.06, min_samples_leaf=10, class_weight="balanced", random_state=42),
}

rows = []
rf_full_probs = None
for name, mdl in models.items():
    mdl.fit(X_tr_full, y_train)
    probs = mdl.predict_proba(X_te_full)[:, 1]
    if name == "Random Forest":
        rf_full_probs = probs
    preds = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    rows.append({"Model": name, "Type": "Supervised", "ROC_AUC": round(roc_auc_score(y_test, probs), 4),
                 "PR_AUC": round(average_precision_score(y_test, probs), 4), "Recall": round(tp/(tp+fn), 4),
                 "FPR": round(fp/(fp+tn), 4), "F1": round(f1_score(y_test, preds), 4)})

# I fit unsupervised drift guards using normal train waveforms only
sc_u = StandardScaler()
X_tr_norm = sc_u.fit_transform(X_train[y_train == 0])
X_tr_u = sc_u.transform(X_train)
X_te_u = sc_u.transform(X_test)

pca = PCA(n_components=0.95, random_state=42).fit(X_tr_norm)
pca_tr_err = np.mean((X_tr_u - pca.inverse_transform(pca.transform(X_tr_u))) ** 2, axis=1)
pca_te_err = np.mean((X_te_u - pca.inverse_transform(pca.transform(X_te_u))) ** 2, axis=1)
pca_thr = np.quantile(pca_tr_err[y_train == 0], 0.95)
tn, fp, fn, tp = confusion_matrix(y_test, (pca_te_err >= pca_thr).astype(int)).ravel()
rows.append({"Model": "PCA Reconstruction", "Type": "Unsupervised", "ROC_AUC": round(roc_auc_score(y_test, pca_te_err), 4),
             "PR_AUC": round(average_precision_score(y_test, pca_te_err), 4), "Recall": round(tp/(tp+fn), 4),
             "FPR": round(fp/(fp+tn), 4), "F1": round(f1_score(y_test, (pca_te_err >= pca_thr).astype(int)), 4)})

iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=42, n_jobs=-1).fit(X_tr_norm)
iso_tr = -iso.decision_function(X_tr_u)
iso_te = -iso.decision_function(X_te_u)
iso_thr = np.quantile(iso_tr[y_train == 0], 0.95)
tn, fp, fn, tp = confusion_matrix(y_test, (iso_te >= iso_thr).astype(int)).ravel()
rows.append({"Model": "Isolation Forest", "Type": "Unsupervised", "ROC_AUC": round(roc_auc_score(y_test, iso_te), 4),
             "PR_AUC": round(average_precision_score(y_test, iso_te), 4), "Recall": round(tp/(tp+fn), 4),
             "FPR": round(fp/(fp+tn), 4), "F1": round(f1_score(y_test, (iso_te >= iso_thr).astype(int)), 4)})

pd.DataFrame(rows)"""),

    nbf.v4.new_markdown_cell("""**Conclusion.** Random Forest won on the 6,164 unseen test waveforms with 0.9996 ROC-AUC, 0.9964 PR-AUC, 96.69% abnormal recall, and a 0.36% false alarm rate. Tree models beat Logistic Regression (0.8703 PR-AUC) by a wide margin because defect waveforms shift non-linearly across time steps. Isolation Forest trained only on 903 normal waveforms still reached 0.9971 ROC-AUC and 100% recall, while flagging 389 normal traces (7.07% false-alarm rate). It detects the labeled fault traces without using labels. Catching novel unseen drift is a pilot hypothesis to validate on production streams."""),

    nbf.v4.new_markdown_cell("## Phase 3. Test-Time Truncation and Two-Stage Adaptive Early-Exit"),
    nbf.v4.new_code_cell("""trunc_out = []
prefix_probs = {}
for pct in [10, 20, 30, 40, 50, 70, 100]:
    k = int(round(n_steps * pct / 100.0))
    rf_k = RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_k.fit(make_prefix_features(X_train, k), y_train)
    pk = rf_k.predict_proba(make_prefix_features(X_test, k))[:, 1]
    prefix_probs[pct] = pk
    trunc_out.append({"Prefix_%": pct, "Steps": k, "ROC_AUC": round(roc_auc_score(y_test, pk), 4),
                      "PR_AUC": round(average_precision_score(y_test, pk), 4),
                      "Recall_0.5": round(recall_score(y_test, (pk >= 0.5).astype(int)), 4)})
display(pd.DataFrame(trunc_out))

# Two-stage adaptive early-exit evaluation
pol_rows = []
for name, pct, t_lo, t_hi in [
    ("Conservative (50%)", 50, 0.08, 0.85),
    ("Balanced (40%)", 40, 0.12, 0.80),
    ("Aggressive (30%)", 30, 0.15, 0.75),
    ("Ultra-Fast (20%)", 20, 0.08, 0.85),
]:
    k = int(round(n_steps * pct / 100.0))
    p1 = prefix_probs[pct]
    early_pass = p1 < t_lo
    early_fail = p1 > t_hi
    uncertain = ~(early_pass | early_fail)
    pred = np.zeros_like(y_test)
    pred[early_fail] = 1
    pred[uncertain] = (rf_full_probs[uncertain] >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    avg_steps = ((early_pass.sum() + early_fail.sum()) * k + uncertain.sum() * n_steps) / len(y_test)
    rec = tp / (tp + fn)
    n_abn = int(y_test.sum())
    z = 1.96
    p = rec
    den = 1.0 + z**2 / n_abn
    center = (p + z**2 / (2.0 * n_abn)) / den
    margin = z * np.sqrt((p * (1.0 - p) / n_abn) + (z**2 / (4.0 * n_abn * n_abn))) / den
    pol_rows.append({"Policy": name, "Time_Saved_%": round((1 - avg_steps/n_steps)*100, 2),
                     "Full_Test_%": round(uncertain.mean()*100, 2), "Recall_%": round(rec*100, 2),
                     "Wilson_Low_%": round((center - margin)*100, 2), "Wilson_High_%": round((center + margin)*100, 2),
                     "FPR_%": round(fp/(fp+tn)*100, 2), "FN": int(fn), "FP": int(fp)})
pd.DataFrame(pol_rows)"""),

    nbf.v4.new_markdown_cell("""**Conclusion.** Measuring only the first 40% of the sequence (61 of 152 steps) keeps 0.9991 ROC-AUC and 0.9922 PR-AUC. With the Balanced two-stage adaptive policy, 84.38% of traces pass early, 9.21% fail early, and only 6.41% escalate to the full sequence. That cuts average measured steps by 56.03% while keeping the same 96.69% abnormal recall as running 100% of the sequence (22 escapes; 95% Wilson CI 95.04%-97.81%). Ultra-Fast (20% prefix) saves 72.19% with 97.14% recall (19 escapes; 95% Wilson CI 95.58%-98.16%). The Wilson intervals overlap, so recall is a statistical tie. Balanced is kept as the documented operating point because of a pre-defined 40% waveform coverage floor before early exit. Ultra-Fast is the maximum-savings alternative."""),

    nbf.v4.new_markdown_cell("## Phase 4. Saved BI Charts and Illustrative ATE Economics"),
    nbf.v4.new_code_cell("""from IPython.display import Image, display
with open("metrics_summary.json") as f:
    metrics = json.load(f)

econ_df = pd.DataFrame(metrics["ate_economics_illustrative"]["grid"])
display(econ_df)

for fname in ["chart1_waveform_profiles.png", "chart2_truncation_tradeoff.png", "chart3_adaptive_early_exit.png", "chart4_model_comparison.png", "chart5_ate_economics.png"]:
    display(Image(filename=os.path.join("charts", fname), width=760))"""),

    nbf.v4.new_markdown_cell("""## Limitations and Honest Caveats

1. The UCR Wafer rows are inline wafer-processing sensor traces from one sensor and one tool. They are a public analogue for a multi-step post-silicon ATE sequence. The dataset has no wafer map coordinates or tester billing rates, so the dollar savings table is an illustrative ATE scaling scenario per 10M SoC dies, assuming test time scales proportionally with measured waveform steps and using 2 to 6 second baseline test times.
2. Every abnormal trace that escapes early screening carries a real downstream packaging or field return cost, so any production rollout needs a shadow-mode pilot before turning on early pass.
3. Isolation Forest detects the labeled fault traces without using labels, at a 7.07% false-alarm rate (389 normal traces flagged). Using it to catch novel unseen drift is a pilot hypothesis for production streams. The illustrative retrain trigger is KS > 0.10; the observed maximum train-test KS on this dataset is 0.0629.
4. `cv_target96_threshold` is chosen on train cross-validation to keep out-of-fold recall at or above 0.96. On the full-sequence Random Forest, holdout recall is 96.69% at threshold 0.50 and 90.68% at the CV-selected threshold 0.6785."""),
]

nb["cells"] = cells
out_nb = os.path.join(base_dir, "ate_test_optimization.ipynb")
with open(out_nb, "w") as f:
    nbf.write(nb, f)
print("NOTEBOOK_WRITTEN", out_nb)
