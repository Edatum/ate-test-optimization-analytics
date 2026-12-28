# Data Sources and Methodology References

## Primary Dataset
- **Name:** UCR Time Series Classification Archive - Wafer Dataset
- **Origin:** R. Olszewski (2001), "Generalized feature extraction for structural pattern recognition in time-series data," Carnegie Mellon University.
- **Public Download URL:** https://www.timeseriesclassification.com/aeon-toolkit/Wafer.zip
- **Downloaded Files:** `Wafer_TRAIN.txt` (1,000 waveforms), `Wafer_TEST.txt` (6,164 waveforms), `Wafer.txt` (original documentation).
- **Verified Structure:** 7,164 unique inline semiconductor wafer fabrication sensor waveforms, 152 sequential time steps each, binary label (-1 abnormal, 1 normal), 0 missing values, 0 infinite values, 0 exact duplicates.
- **Data Audit Note:** The bundled `Wafer.txt` documentation states 10.7% abnormal in train and 12.1% in test. Direct verification of the downloaded files shows 9.70% abnormal in train (97 of 1,000) and 10.79% abnormal in test (665 of 6,164), or 10.64% overall (762 of 7,164). All numbers in this project come from direct file verification.

## Illustrative ATE Cost Model Assumptions
The UCR Wafer dataset does not include tester billing rates or die test durations. To translate the verified 56.03% adaptive test-time reduction into test-floor capacity and cost impact, I built an explicit illustrative sensitivity model clearly labeled in every chart and slide:
- Annual volume: 10,000,000 SoC dies per year
- Baseline ATE test time per die: 2.0s, 4.0s (base case), and 6.0s
- ATE operating cost rate: USD 0.04/sec, USD 0.06/sec (base case, USD 216/hr), and USD 0.08/sec
- Productive tester availability: 7,000 hours per tester per year
