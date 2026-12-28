# Data Sources and Methodology References

## Primary Dataset
- **Name:** UCR Time Series Classification Archive - Wafer Dataset
- **Origin:** R. Olszewski (2001), "Generalized feature extraction for structural pattern recognition in time-series data," Carnegie Mellon University.
- **Public Download URL:** https://www.timeseriesclassification.com/aeon-toolkit/Wafer.zip
- **Downloaded Files:** `Wafer_TRAIN.txt` (1,000 waveforms), `Wafer_TEST.txt` (6,164 waveforms), `Wafer.txt` (original documentation).
- **What the raw rows are:** `data/Wafer.txt` states that each series is the set of measurements recorded by one inline process-control sensor while one wafer was processed by one tool. These rows are inline wafer-processing sensor traces, not post-silicon ATE tester logs.
- **How this project uses them:** The 152-step traces are a public time-series analogue for a multi-step post-silicon ATE sequence. Early-exit results describe waveform screening on this analogue. They are not measured ATE tester outcomes.
- **Verified Structure:** 7,164 unique inline wafer-processing sensor waveforms, 152 sequential time steps each, binary label (`-1` abnormal, `1` normal), 0 missing values, 0 infinite values, 0 exact duplicates.
- **Data Audit Note:** The bundled `Wafer.txt` documentation states 10.7% abnormal in train and 12.1% in test. Direct verification of the downloaded files shows 9.70% abnormal in train (97 of 1,000) and 10.79% abnormal in test (665 of 6,164), or 10.64% overall (762 of 7,164). All numbers in this project come from direct file verification.
- **Extreme-value check:** 821 traces have at least one standardized reading with `|value| > 5`. Among those 821 traces, 7.31% are abnormal (60 of 821). Among the remaining 6,343 traces, 11.07% are abnormal (702 of 6,343). Extreme magnitude is therefore not a reliable fault marker on this dataset. The traces were kept in the analysis; they were not given a separate flag column.

## Data Dictionary

| Field | Meaning |
| --- | --- |
| Label | First column of each UCR row. `-1` = abnormal, `1` = normal. Models map abnormal to 1 and normal to 0. |
| Time steps `t0` to `t151` | 152 standardized inline sensor readings. Sequence length is uniform. |
| Train / test split | Official UCR split: 1,000 train waveforms and 6,164 holdout test waveforms. |

### Engineered prefix features (`make_prefix_features`)

For a prefix of the first `k` steps, the model uses the `k` raw readings plus these 13 summary features:

1. Prefix mean
2. Prefix standard deviation
3. Prefix minimum
4. Prefix maximum
5. Prefix 25th percentile
6. Prefix 50th percentile
7. Prefix 75th percentile
8. Last prefix reading minus first prefix reading
9. Mean of squared prefix readings
10. Maximum absolute first difference
11. Mean absolute first difference
12. Relative index of the prefix maximum (`argmax / k`)
13. Relative index of the prefix minimum (`argmin / k`)

## Decision Log

These choices were fixed before holdout scoring and are recorded so a reviewer can see why each operating point exists.

| Decision | Value | Why it was chosen |
| --- | --- | --- |
| Early-exit prefix | 40% (61 of 152 steps) | Pre-defined waveform coverage floor: a trace must be measured through step 61 before the Balanced policy may pass or fail it early. This is an engineering coverage rule, not a claim that 40% is empirically safer than a 20% prefix. |
| Balanced probability bands | Pass if score `< 0.12`; fail if score `> 0.80` | Medium uncertainty band. Scores inside `[0.12, 0.80]` escalate to the full 152-step model. |
| CV recall target | 0.96 | `cv_target96_threshold` is the highest train-CV threshold that still keeps out-of-fold recall at or above 0.96. Holdout recall at that threshold can be lower. For Random Forest on the full sequence, holdout recall at threshold 0.50 is 96.69%, while holdout recall at the CV-selected threshold 0.6785 is 90.68%. |
| Retrain trigger | Illustrative `KS > 0.10` | Proposed monitoring rule for a production pilot. It was not fired on this dataset: the observed maximum train-test KS is 0.0629. |
| Documented operating point | Balanced (40% prefix) | Kept because of the 40% coverage floor. Ultra-Fast (20% prefix) saves more measured steps (72.19% vs 56.03%) with a statistically tied recall (97.14% vs 96.69%; overlapping 95% Wilson intervals 95.58%-98.16% vs 95.04%-97.81%). |

## Illustrative ATE Cost Model Assumptions
The UCR Wafer dataset does not include tester billing rates or ATE test durations. The "per 10M SoC dies" figures are an illustrative scaling scenario that assumes ATE test time scales proportionally with the number of measured waveform steps. To translate a verified adaptive test-time reduction into test-floor capacity and cost impact, the project uses this explicit sensitivity model, labeled as illustrative on every chart and slide:
- Annual volume: 10,000,000 SoC dies per year
- Baseline ATE test time per die: 2.0s, 4.0s (base case), and 6.0s
- ATE operating cost rate: USD 0.04/sec, USD 0.06/sec (base case, USD 216/hr), and USD 0.08/sec
- Productive tester availability: 7,000 hours per tester per year
- Time-saved input for the published economics grid: Balanced policy, 56.03%
