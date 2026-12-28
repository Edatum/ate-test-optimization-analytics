# Post-Silicon ATE Test Time Optimization and Process Drift Analytics

An adaptive two-stage test policy that decides early whether a die is clearly normal or abnormal, using only the first part of its wafer sensor trace.

**Decision this analysis enables:** whether an ATE test flow can stop early on most dies to free tester capacity, and how much abnormal-die recall would be given up by doing so.

**[View Visual Case Study in Notion](https://app.notion.com/p/443713db3510816784fdf65c4d0ea9d0)** · **[Full EdoAnalytics Portfolio](https://app.notion.com/p/43a713db3510814eb1dae7df923ae284)**

---

## Headline KPIs

| KPI | Definition | Calculation base | Verified value | Source |
| --- | --- | --- | --- | --- |
| Full-sequence holdout ROC-AUC | Ranking quality of the Random Forest using all 152 time steps | Official holdout: 6,164 test waveforms (665 abnormal) | **0.9996** (PR-AUC 0.9964) | [metrics_summary.json](metrics_summary.json) → model_results |
| Adaptive test-time reduction | Reduction in average measured steps versus testing the full sequence | Balanced policy (40% prefix, medium band), 6,164 test waveforms | **56.03%** (average 66.83 of 152 steps) | metrics_summary.json → adaptive_policies |
| Abnormal recall under the policy | Share of abnormal test dies flagged by the adaptive policy | 665 abnormal test waveforms | **96.69%** (escape rate 3.31%) | metrics_summary.json → adaptive_policies |
| Stability | Mean holdout ROC-AUC of the 40%-prefix model across repeated training subsamples | 20 seeds | **0.9986 ± 0.0005** | metrics_summary.json → stress_tests |

## Business and Engineering Problem

ATE test time is a direct cost driver in post-silicon screening. If a classifier can decide early that a die is clearly normal or clearly abnormal, most dies can skip the rest of the test. This project measures how much of the waveform is needed, designs early-exit policies, and checks model stability and calibration.

**Data.** [UCR Time Series Classification Archive, Wafer dataset](https://www.timeseriesclassification.com/description.php?Dataset=Wafer) (R. Olszewski, 2001): 7,164 unique inline wafer sensor waveforms of 152 time steps, with no missing values and no duplicates. Official split: 1,000 training waveforms (97 abnormal, 9.70%) and 6,164 test waveforms (665 abnormal, 10.79%). The bundled Wafer.txt documentation reports slightly different abnormal rates; all figures here come from direct verification of the files (see [sources.md](sources.md)).

## Observed Findings

- Normal and abnormal traces already diverge early in the sequence (peak separation at step t8, KS = 0.6549), which is what makes early exit possible.
- A model using only the first 40% of the sequence (61 of 152 steps) keeps holdout ROC-AUC 0.9991 and PR-AUC 0.9922.
- Under the Balanced policy, 84.38% of dies pass early, 9.21% fail early, and only 6.41% go on to the full test.
- An Ultra-Fast policy (20% prefix) reaches a 72.19% test-time reduction with 97.14% recall.
- Scores are well calibrated: dies scored 0.0-0.1 (n = 5,247) had a 0.00% actual abnormal rate, and dies scored 0.8-1.0 (n = 586) had 99.49%.
- The unsupervised Isolation Forest reaches holdout ROC-AUC 0.9971 with 100% recall, which makes it a candidate guard for unseen drift patterns.

![Two-stage adaptive early-exit cuts ATE time while keeping high recall](charts/chart3_adaptive_early_exit.png)

![Random Forest retains near-peak accuracy using only 40% of test steps](charts/chart2_truncation_tradeoff.png)

## Scope, Assumptions & Limitations (What This Analysis Does Not Say)

**Observed facts.** All KPI values come from metrics_summary.json, which is reproduced exactly by re-running [analyze_ate.py](analyze_ate.py) after extracting data/Wafer.zip.

**Assumptions (illustrative, not measured).**
- The economics model assumes 10M dies per year, baseline test times of 2, 4, or 6 seconds per die, tester costs of USD 0.04-0.08 per second, and 7,000 productive hours per tester-year. In the base case (4 s, USD 0.06/s), the 56.03% reduction equals about 6,226 tester-hours and USD 1.34M per year. These are scenario assumptions, not tester billing data.
- Test time is treated as proportional to the number of measured steps.

**What the data does not contain.**
- Wafer-map coordinates, PVT corner tags, tester IDs, or real test durations and costs.
- More than one sensor channel per wafer.

**Method caveats.**
- Results come from one public dataset; near-perfect separation on this dataset may not transfer to other products or failure modes.
- Every escaped defect carries downstream cost, so recall trade-offs must be judged with real escape costs.

**Hypotheses to test, not guaranteed outcomes.** Running the adaptive policy in shadow mode alongside full tests, and keeping the unsupervised guard on sampled full-length tests, are proposed pilots to validate on production tester data.

## Repository Structure

~~~text
ate-test-optimization-analytics/
├── README.md
├── ate_test_optimization.ipynb                 # Executed analysis notebook with outputs
├── analyze_ate.py                              # Audit, models, truncation study, adaptive policies, economics
├── fix_charts.py                               # Final chart styling pass
├── build_notebook.py                           # Rebuilds the notebook
├── build_deck.py                               # Rebuilds the PowerPoint deck
├── metrics_summary.json                        # All reported metrics
├── sources.md                                  # Dataset reference and cost-model assumptions
├── requirements.txt
├── .gitignore
├── data/
│   ├── Wafer.zip                               # Original UCR archive (extract before running, see below)
│   └── Wafer.txt                               # Original dataset documentation
├── charts/                                     # 5 BI charts (PNG)
├── Qualcomm_SoC_ATE_Test_Optimization_Eduardo_Santos.pptx
└── Qualcomm_SoC_ATE_Test_Optimization_Eduardo_Santos.pdf           # Executive presentation (9 slides)
~~~

## Tech Stack

Python, pandas, NumPy, SciPy, scikit-learn (Random Forest, HistGradientBoosting, Logistic Regression, PCA reconstruction, Isolation Forest), Matplotlib, Jupyter Notebook, python-pptx. Executive presentation in PowerPoint and PDF.

## How to Run

The extracted waveform files are not stored in the repository to keep it small. data/Wafer.zip contains them, so unzip it first:

~~~bash
git clone https://github.com/Edatum/ate-test-optimization-analytics.git
cd ate-test-optimization-analytics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

unzip data/Wafer.zip -d data/    # creates Wafer_TRAIN.txt, Wafer_TEST.txt and the .arff/.ts copies

python analyze_ate.py            # reruns the analysis, rewrites metrics_summary.json and charts/
python fix_charts.py             # applies the final chart styling
jupyter notebook ate_test_optimization.ipynb
~~~

The scripts locate data/ and charts/ relative to their own folder. The notebook uses paths relative to the repository root, so start Jupyter from that folder.

## Data Source Attribution

Wafer dataset, UCR Time Series Classification Archive, originally from R. Olszewski (2001), "Generalized feature extraction for structural pattern recognition in time-series data," Carnegie Mellon University. Download: https://www.timeseriesclassification.com/aeon-toolkit/Wafer.zip. Used for educational portfolio purposes.

---

**Eduardo Santos Flores** · EdoAnalytics · [LinkedIn](https://www.linkedin.com/in/biengineer) · [Notion Portfolio](https://app.notion.com/p/43a713db3510814eb1dae7df923ae284)
