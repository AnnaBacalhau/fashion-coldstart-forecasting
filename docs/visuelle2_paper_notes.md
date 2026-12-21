# Visuelle 2.0: notes from the paper and the authors' code

Sources, read on 2026-12-21:
- Paper: Skenderi et al., *The Multi-Modal Universe of Fast-Fashion: The Visuelle 2.0 Benchmark*,
  CVPR Workshops 2022, arXiv [2204.06972](https://arxiv.org/abs/2204.06972) (v2 HTML; the CVF PDF was not accessible).
- Code: [HumaticsLAB/visuelle2.0-code](https://github.com/HumaticsLAB/visuelle2.0-code) (`dataset.py`, `utils.py`).

## Dataset (as described by the paper)
- 5,355 products of Nuna Lie (Italian fast fashion), 110 shops, sales Nov 2016 – Dec 2019
  (the introduction says "6 seasons ... 2016–2020": inconsistent in the text).
- Per item x shop x size x week: sales, inventory, restock flag; discount (%) per item x shop.
  The benchmark files aggregate sizes.
- One image per product (white background), category (27 values), color (10), fabric (59), release date.
- Google Trends for each category / color / fabric, from 52 weeks before release; weather; 667,086 anonymised customers.
- Prices are max-normalised for confidentiality.

## Tasks and split in the paper
- **SO-fore2-10**: observe the first 2 weeks of an item in a shop, forecast weeks 3–12.
- **SO-fore2-1**: one-week-ahead from the two previous weeks.
- **Demand forecasting** of new products (no past sales, image only): one row of Table 1.
- Split: the test set holds "the 10 % most recent item-shop pairs", so training items were always released earlier.

## Metrics (authors' code, `utils.py`)
```python
mae = mean_absolute_error(gt, forecasts)
wape = 100 * (np.sum(np.abs(gt - forecasts)) / np.sum(gt))
```
Computed on un-normalised sales (multiplied by `stfore_sales_norm_scalar.npy`).

## Published results (verbatim)
Table 1 - SO-fore2-10 (first row: demand forecasting without past sales)

| Method | WAPE | MAE |
|---|---|---|
| Demand CrossAttnRNN w/ image (no past sales) | 89.02 | 0.99 |
| Naive | 118.176 | 1.31 |
| SES | 111.265 | 1.23 |
| kNN | 91.13 | 1.01 |
| kNN + image | 97.97 | 1.06 |
| CrossAttnRNN | 87.39 | 0.97 |
| CrossAttnRNN w/ image | 85.65 | 0.94 |

Table 2 - SO-fore2-1

| Method | WAPE | MAE |
|---|---|---|
| Naive | 101.922 | 1.13 |
| SES | 97.85 | 1.08 |
| kNN | 91.11 | 1.01 |
| kNN + image | 92.97 | 1.02 |
| CrossAttnRNN | 87.86 | 0.97 |
| CrossAttnRNN w/ images | 86.71 | 0.96 |

## How comparable is this project? (read before quoting any comparison)
- The closest task is **"Demand CrossAttnRNN w/ image"** (WAPE 89.02): new products, no past sales.
- The paper works at **item x shop** level; this project forecasts at **product** level (all shops added up).
  Summing over shops cancels part of the noise, so product-level WAPE is expected to be LOWER for the
  same model quality. The pipeline therefore also reports WAPE / MAE at item x shop level
  (product forecast split over its shops by their past sales): see docs/results.md.
- The paper's test set is the 10 % most recent item-shop pairs; ours is the last full season.
- Conclusion: report the paper's numbers as **context**, not as a head-to-head ranking, unless both the
  level and the split are matched.
