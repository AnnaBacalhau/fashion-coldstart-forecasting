# Results on Visuelle 2.0 (run of 2026-12-21)

Produced by `uv run python -m fashion_coldstart.pipeline --data visuelle` (35 s on a MacBook Air M4, CPU).
Source files: `reports/results/*_visuelle.csv`. MLflow experiment `coldstart-visuelle`.

## Setup
- **Train** SS17–AW18 (3,424 products) · **Calibration** SS19 (810) · **Test** AW19 (1,019).
- Date cut-offs: calibration from 2018-12-10, test from 2019-06-10; 102 products (≈2 %) launched on the
  wrong side of a boundary were excluded (train 31, calibration 36, test 35).
- Leakage check: no hard leakage. Soft overlap flagged: 370 calibration products are still on sale when
  the test season starts (used only to size intervals; time-series contexts are cut at the test start).
- Target: units sold in the first 12 weeks after launch, per product (all 110 shops added up).
- Visuelle 2.0 has **no size information**: size-level results are not possible on this dataset.

## Accuracy and interval coverage (test season AW19)
WAPE, bias and item x shop columns in %, coverage in % of actual values inside the interval
(target: 50 and 80). `_total` = the 12-week total per product; `item_shop` = the paper's level.

| method | WAPE_% | MAE | bias_% | WAPE_total_12w_% | coverage_50 | coverage_80 | coverage_total_80 | WAPE_item_shop_% | MAE_item_shop |
|---|---|---|---|---|---|---|---|---|---|
| gradient_boosting | 76.7 | 20.47 | -41.4 | 72.5 | 49.7 | 81.4 | 81.4 | 103.6 | 1.18 |
| gradient_boosting_poisson | 80.9 | 21.57 | -16.2 | 75.1 | 52.2 | 80.5 | 81.6 | 114.6 | 1.31 |
| category_average | 82.8 | 22.09 | -13.1 | 77.6 | 55.7 | 83.3 | 84.0 | 117.1 | 1.34 |
| knn_analogues | 92.5 | 24.66 | 13.0 | 86.0 | 53.8 | 82.3 | 83.6 | 131.6 | 1.5 |
| chronos_category | 92.8 | 24.75 | 4.0 | 88.2 | 54.3 | 84.0 | 86.6 | 128.7 | 1.47 |
| chronos_trends | 93.1 | 24.83 | 14.4 | 86.7 | 53.6 | 82.7 | 83.9 | 132.4 | 1.51 |
| croston | 94.2 | 25.12 | 5.3 | 89.3 | 52.3 | 83.2 | 84.5 | 130.0 | 1.49 |
| arima | 98.7 | 26.32 | 11.5 | 94.2 | 51.8 | 83.3 | 85.0 | 134.9 | 1.54 |
| ets | 121.1 | 32.3 | 39.7 | 116.8 | 47.3 | 86.2 | 86.6 | 158.0 | 1.81 |

## Simulated business cost, relative to the category average (negative = cheaper)
Ordering the conformal quantile of the 12-week total that minimises the cost
(ratio = cost of one unsold unit : cost of one missed sale).

| method | 1:1 | 1:2 | 1:4 | 2:1 |
|---|---|---|---|---|
| gradient_boosting | -6.5 | -11.7 | 3.2 | 2.3 |
| gradient_boosting_poisson | -3.2 | -6.6 | -4.7 | -1.4 |
| category_average | 0.0 | 0.0 | 0.0 | 0.0 |
| knn_analogues | 10.9 | 13.0 | -0.1 | -1.9 |
| chronos_trends | 11.8 | 13.9 | 0.2 | -2.2 |
| chronos_category | 13.7 | 15.9 | 8.3 | 1.5 |
| croston | 15.2 | 18.4 | 10.9 | 1.2 |
| arima | 21.5 | 28.4 | 18.1 | 1.5 |
| ets | 50.5 | 63.8 | 42.1 | 5.9 |

## What the numbers say
1. **Gradient boosting is the most accurate** (WAPE 76.7 % vs 82.8 % for the naive category average),
   but it **under-forecasts by 41 %**: trained on log(1 + sales), it predicts something close to the
   median, not the mean. The **Poisson** version cuts the bias to −16 %, at a small WAPE cost.
2. **Which one is "best" depends on the cost of errors**: log boosting saves 6.5 % (1:1) and 11.7 % (1:2);
   when a missed sale costs 4x an unsold unit, only the Poisson version beats the baseline (−4.7 %).
   When unsold stock costs more (2:1), no method gains more than ~2 %.
3. **Analogues (kNN on CLIP + attributes), Chronos and the classical time-series baselines do not beat
   the category average.** Honest negative result: the category already carries most of the signal
   that these methods use.
4. **Conformal intervals are well calibrated on average** (80 % intervals: 80.5–86.2 % coverage), but
   **not in every category**: e.g. gradient boosting's 80 % interval covers only 59 % of long dresses and
   65 % of medium coats (`coverage_by_category_visuelle.csv`). Per-category (Mondrian) conformal is the fix.
5. Total runtime 35 s; CLIP embeddings of 5,355 images ≈ 75 s, computed once.

## Comparison with the Visuelle 2.0 paper (context, not a ranking)
- Closest paper setting: new-product demand forecasting with images, **item x shop** level, WAPE **89.02**,
  MAE **0.99** (CrossAttnRNN, Table 1 of the paper).
- This project at item x shop level (product forecast split over its shops by their past sales):
  best WAPE **103.6**, MAE **1.18** (gradient boosting) — worse than the paper's deep model.
- Not directly comparable: different test sets (paper: 10 % most recent item-shop pairs; here: the whole
  AW19 season) and our shop split is a simple rule, not learned.

## Limitations
- No sizes in the data: the "per size" goal cannot be evaluated.
- Soft overlap between calibration and test calendar weeks (see Setup).
- One unreadable image (AI19/04442.png) replaced by its category's mean embedding.
- Negative weekly sales (returns, 3,386 of 1.28 M values) clipped at 0.
- Hyper-parameters are defaults (no tuning), on purpose: no test-set selection.
- Single test season: results could differ for a spring-summer season.
