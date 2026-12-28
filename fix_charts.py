import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
base_dir = BASE_DIR
data_dir = os.path.join(base_dir, "data")
charts_dir = os.path.join(base_dir, "charts")

with open(os.path.join(base_dir, "metrics_summary.json")) as f:
    summary = json.load(f)

train_raw = np.loadtxt(os.path.join(data_dir, "Wafer_TRAIN.txt"))
y_train = (train_raw[:, 0] == -1.0).astype(int)
X_train = train_raw[:, 1:]
n_steps = X_train.shape[1]
sep_ks = np.array([float(ks_2samp(X_train[y_train == 0, t], X_train[y_train == 1, t])[0]) for t in range(n_steps)])

trunc_rows = summary["truncation"]
adaptive_policies = summary["adaptive_policies"]
model_results = summary["model_results"]
econ_grid = summary["ate_economics_illustrative"]["grid"]
bal_pct = summary["ate_economics_illustrative"]["time_saved_pct"]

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

# CHART 1: Waveform profiles with clean non-overlapping annotation
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 4.8), gridspec_kw={"height_ratios": [2.2, 1.05]}, sharex=True)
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
ax2.set_ylim(0, 0.88)
ax2.grid(axis="y", color=GRID, lw=0.7)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
top_t = int(np.argmax(sep_ks))
ax2.annotate(f"Peak signal at t{top_t} (KS={sep_ks[top_t]:.2f})", xy=(top_t, sep_ks[top_t]),
             xytext=(46, 0.72), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0),
             fontsize=8.3, fontweight="bold", color=NAVY)
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart1_waveform_profiles.png"), dpi=300)
plt.close()

# CHART 2: Truncation curve with 4-decimal labels so 0.9996 does not round to 1.000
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
ax.text(41.5, 0.950, "40% prefix zone\n(60% raw time cut)", fontsize=8.3, color=MID_BLUE, fontweight="bold")

for p_mark in [20, 40, 100]:
    r_m = [r for r in trunc_rows if r["pct"] == p_mark][0]
    ax.annotate(f"{r_m['test_roc_auc']:.4f}", (p_mark, r_m["test_roc_auc"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, fontweight="bold", color=NAVY)
    ax.annotate(f"{r_m['test_pr_auc']:.4f}", (p_mark, r_m["test_pr_auc"]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, fontweight="bold", color=BLUE)

ax.set_xlabel("Share of Test Sequence Measured (%)", fontsize=9.5, fontweight="bold", color=NAVY)
ax.set_ylabel("Holdout Test Score", fontsize=9.5, fontweight="bold", color=NAVY)
ax.set_title("Random Forest Retains Near-Peak Accuracy Using Only 40% of Test Steps", fontsize=11.2, fontweight="bold", color=NAVY, loc="left", pad=10)
ax.set_xticks(pcts)
ax.set_xticklabels([f"{p}%" for p in pcts])
ax.set_ylim(0.89, 1.025)
ax.grid(True, color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.3, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart2_truncation_tradeoff.png"), dpi=300)
plt.close()

# CHART 3: Two-stage adaptive early-exit with zero label overlap
fig, ax1 = plt.subplots(figsize=(8.0, 4.4))
p_labels = ["Conservative\n(50% prefix)", "Balanced\n(40% prefix)", "Aggressive\n(30% prefix)", "Ultra-Fast\n(20% prefix)"]
t_saved = [p["time_saved_pct"] for p in adaptive_policies]
rec_pct = [p["recall"] * 100 for p in adaptive_policies]
full_pct = [p["full_test_pct"] for p in adaptive_policies]

x = np.arange(len(p_labels))
w = 0.36
b1 = ax1.bar(x - w/2, t_saved, width=w, color=BLUE, label="Avg ATE Test Time Saved (%)")
b2 = ax1.bar(x + w/2, full_pct, width=w, color=LIGHT_BLUE, edgecolor=MID_BLUE, lw=0.8, label="Dies Escalated to Full Test (%)")

for bar in b1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
for bar in b2:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, color=MID_BLUE)

ax1.set_ylabel("Share of Test Time / Volume (%)", fontsize=9.5, fontweight="bold", color=NAVY)
ax1.set_ylim(0, 112)
ax1.set_xticks(x)
ax1.set_xticklabels(p_labels, fontsize=8.8)
ax1.grid(axis="y", color=GRID, lw=0.7)
ax1.spines["top"].set_visible(False)

ax2 = ax1.twinx()
ax2.plot(x, rec_pct, color=NAVY, marker="D", ms=6.5, lw=2.2, label="Abnormal Recall (%)")
for xi, rv in zip(x, rec_pct):
    ax2.annotate(f"{rv:.1f}%", (xi, rv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=NAVY)
ax2.set_ylabel("Abnormal Defect Recall (%)", fontsize=9.5, fontweight="bold", color=NAVY)
ax2.set_ylim(75, 102.5)
ax2.spines["top"].set_visible(False)

ax1.set_title("Two-Stage Adaptive Early-Exit Cuts ATE Time While Keeping High Recall", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=12)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8, loc="upper left", ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart3_adaptive_early_exit.png"), dpi=300)
plt.close()

# CHART 4: Model comparison with legend cleanly above bars and 4-decimal precision
fig, ax = plt.subplots(figsize=(8.0, 4.4))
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
    ax.text(w_v + 0.012, b.get_y() + b.get_height()/2, f"{w_v:.4f}", va="center", fontsize=8.2, fontweight="bold", color=NAVY)
for b in bars_pr:
    w_v = b.get_width()
    ax.text(w_v + 0.012, b.get_y() + b.get_height()/2, f"{w_v:.4f}", va="center", fontsize=8.2, fontweight="bold", color=MID_BLUE)

ax.set_yticks(y_pos)
ax.set_yticklabels(short_names, fontsize=8.8)
ax.invert_yaxis()
ax.set_xlim(0, 1.15)
ax.set_xlabel("Holdout Test Score (n = 6,164 unseen waveforms)", fontsize=9.5, fontweight="bold", color=NAVY)
ax.set_title("Supervised Models Lead Screening and Unsupervised Models Add Drift Guard", fontsize=10.3, fontweight="bold", color=NAVY, loc="left", pad=26)
ax.grid(axis="x", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.3, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart4_model_comparison.png"), dpi=300)
plt.close()

# CHART 5: Illustrative ATE savings with escaped currency labels (no LaTeX math mode)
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
    lbl = f"ATE rate USD {cr:.2f}/sec (USD {int(cr*3600)}/hr)"
    bars = ax.bar(x + (i - 1) * w, vals_k, width=w, color=colors_e[i], edgecolor=MID_BLUE if i == 0 else "none", label=lbl)
    for b in bars:
        hv = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, hv + 50, f"${hv:,.0f}K", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)

ax.set_xticks(x)
ax.set_xticklabels([f"{bs:.0f} sec/die\nbaseline" for bs in base_secs], fontsize=9)
ax.set_ylabel("Annual ATE Cost Avoided (USD Thousands)", fontsize=9.5, fontweight="bold", color=NAVY)
ax.set_title(f"Illustrative ATE Savings per 10M Dies/Yr ({bal_pct:.1f}% Adaptive Time Cut)", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)
ax.set_ylim(0, max(g["annual_savings_usd"] / 1000.0 for g in econ_grid) * 1.18)
ax.grid(axis="y", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(charts_dir, "chart5_ate_economics.png"), dpi=300)
plt.close()
print("CHARTS_FIXED")
