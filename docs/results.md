# Results on Visuelle 2.0 (run of 2026-12-23)

Produced by `uv run python -m fashion_coldstart.pipeline --data visuelle` (35 s on a MacBook Air M4, CPU).
Source files: `reports/results/*_visuelle.csv`.
Photos are flattened onto a **white** background before CLIP (the PNGs are transparent; an
earlier run of 2026-12-21 had them on black by mistake: see the last section). MLflow experiment `coldstart-visuelle`.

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
| gradient_boosting | 75.4 | 20.12 | -43.0 | 71.6 | 50.9 | 79.8 | 81.2 | 102.2 | 1.17 |
| gradient_boosting_poisson | 79.7 | 21.24 | -17.8 | 74.3 | 52.6 | 79.9 | 80.2 | 113.2 | 1.29 |
| category_average | 82.8 | 22.09 | -13.1 | 77.6 | 55.7 | 83.3 | 84.0 | 117.1 | 1.34 |
| knn_analogues | 91.9 | 24.50 | 13.2 | 85.9 | 54.6 | 82.8 | 81.7 | 131.0 | 1.50 |
| chronos_trends | 92.6 | 24.69 | 14.7 | 86.6 | 55.1 | 83.3 | 82.4 | 131.9 | 1.51 |
| chronos_category | 92.8 | 24.75 | 4.0 | 88.2 | 54.3 | 84.0 | 86.6 | 128.7 | 1.47 |
| croston | 94.2 | 25.12 | 5.3 | 89.3 | 52.3 | 83.2 | 84.5 | 130.0 | 1.49 |
| arima | 98.7 | 26.32 | 11.5 | 94.2 | 51.8 | 83.3 | 85.0 | 134.9 | 1.54 |
| ets | 121.1 | 32.30 | 39.7 | 116.8 | 47.3 | 86.2 | 86.6 | 158.0 | 1.81 |

## Simulated business cost, relative to the category average (negative = cheaper)
Ordering the conformal quantile of the 12-week total that minimises the cost
(ratio = cost of one unsold unit : cost of one missed sale).

| method | 1:1 | 1:2 | 1:4 | 2:1 |
|---|---|---|---|---|
| gradient_boosting | -7.7 | -12.0 | 3.9 | 2.0 |
| gradient_boosting_poisson | -4.2 | -7.1 | -4.7 | -1.4 |
| category_average | 0.0 | 0.0 | 0.0 | 0.0 |
| knn_analogues | 10.7 | 12.7 | -0.5 | -2.7 |
| chronos_trends | 11.7 | 14.0 | -0.1 | -2.9 |
| chronos_category | 13.7 | 15.9 | 8.3 | 1.5 |
| croston | 15.2 | 18.4 | 10.9 | 1.2 |
| arima | 21.5 | 28.4 | 18.1 | 1.5 |
| ets | 50.5 | 63.8 | 42.1 | 5.9 |

## What the numbers say
1. **Gradient boosting is the most accurate** (WAPE 75.4 % vs 82.8 % for the naive category average),
   but it **under-forecasts by 43 %**: trained on log(1 + sales), it predicts something close to the
   median, not the mean. The **Poisson** version cuts the bias to −18 %, at a small WAPE cost.
2. **Which one is "best" depends on the cost of errors**: log boosting saves 7.7 % (1:1) and 12.0 % (1:2);
   when a missed sale costs 4x an unsold unit, only the Poisson version beats the baseline (−4.7 %).
   When unsold stock costs more (2:1), no method gains more than ~3 %.
3. **Analogues (kNN on CLIP + attributes), Chronos and the classical time-series baselines do not beat
   the category average.** Honest negative result: the category already carries most of the signal
   that these methods use.
4. **Conformal intervals are well calibrated on average** (80 % intervals: 79.8–86.2 % coverage), but
   **not in every category**: e.g. gradient boosting's 80 % interval covers only 56 % of kimono dresses,
   59 % of medium coats and 61 % of long dresses (`coverage_by_category_visuelle.csv`). Per-category (Mondrian) conformal is the fix.
5. Total runtime 35 s; CLIP embeddings of 5,355 images ≈ 75 s, computed once.

## Product by product: who wins where (12-week totals, 4 main methods)
`method_shares_visuelle.csv` and `error_by_sales_quarter_visuelle.csv`.

| method | best on % of products | worst on % | forecast too low on % |
|---|---|---|---|
| gradient_boosting | 41.0 | 30.6 | 55.1 |
| category_average | 24.0 | 28.5 | 36.4 |
| knn_analogues | 21.1 | 34.2 | 30.9 |
| gradient_boosting_poisson | 13.8 | 6.8 | 42.5 |

Total absolute error (units) by quarter of actual sales (median 12-week sales in brackets):

| products | category_average | gradient_boosting | gradient_boosting_poisson | knn_analogues |
|---|---|---|---|---|
| Q1 smallest sellers (39) | 57,883 | **27,584** | 44,978 | 67,404 |
| Q2 (122) | 34,775 | **17,846** | 32,230 | 53,528 |
| Q3 (252) | **21,233** | 29,609 | 27,933 | 39,496 |
| Q4 best sellers (603) | 139,076 | 158,481 | 137,237 | **119,636** |

Log gradient boosting halves the error on small and medium sellers but is the worst on best
sellers, which every method under-forecasts (mean error −618 units for it, −533 for the category
average, −398 for kNN). The Poisson version is rarely the worst (6.8 % of products). Best sellers
carry most units, hence the cost results above.

## Comparison with the Visuelle 2.0 paper (context, not a ranking)
- Closest paper setting: new-product demand forecasting with images, **item x shop** level, WAPE **89.02**,
  MAE **0.99** (CrossAttnRNN, Table 1 of the paper).
- This project at item x shop level (product forecast split over its shops by their past sales):
  best WAPE **102.2**, MAE **1.17** (gradient boosting) — worse than the paper's deep model.
- **Most of that gap comes from our shop split, not from the product forecast.** Given a *perfect*
  product forecast (the real sales), our split rule alone gives WAPE **90.7** at item x shop level,
  already worse than the paper's 89.02. Even the real 12-week share of each shop (not knowable before
  launch) leaves WAPE **66.7**: one product in one shop sells 1.14 units a week on average, and 39 %
  of those weeks are zero (`item_shop_split_check_visuelle.csv`).
- Not directly comparable: different test sets (paper: 10 % most recent item-shop pairs; here: the whole
  AW19 season); our shop split is a simple rule, not learned; and the paper's new-product row may be
  scored on a different set of weeks.

## Limitations
- No sizes in the data: the "per size" goal cannot be evaluated.
- Soft overlap between calibration and test calendar weeks (see Setup).
- One unreadable image (AI19/04442.png) replaced by its category's mean embedding.
- Transparent PNG backgrounds are flattened onto white before CLIP (fixed on 2026-12-23). With the
  earlier black backgrounds, image-based methods were slightly worse (gradient boosting WAPE 76.7 %
  instead of 75.4 %); the four methods without images were unchanged, and no conclusion changed.
- Negative weekly sales (returns, 3,386 of 1.28 M values) clipped at 0.
- Hyper-parameters are defaults (no tuning), on purpose: no test-set selection.
- Single test season: results could differ for a spring-summer season.
