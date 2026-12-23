# Fashion cold-start sales forecasting

[![CI](https://github.com/AnnaBacalhau/fashion-coldstart-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/AnnaBacalhau/fashion-coldstart-forecasting/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY-NC-SA 4.0](https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

> **Licensing**
> - **Code** (this repository): [MIT](LICENSE).
> - **Data**: [Visuelle 2.0](https://humaticslab.github.io/forecasting/visuelle) by Geri Skenderi,
>   Christian Joppi, Matteo Denitto, Berniero Scarpa and Marco Cristani
>   ([HumaticsLAB/visuelle2.0-code](https://github.com/HumaticsLAB/visuelle2.0-code)), licensed under
>   [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): **non-commercial use only**,
>   with attribution. Results derived from the data (forecasts, tables, figures) are shared under the
>   same licence. The raw data is not included here: download it from the authors.

How many units of a garment that has **never been sold** should a retailer order?
This project forecasts the first 12 weeks of sales of new fashion products from what is known
**before launch** (photo, attributes, price, Google Trends, similar past products), turns each
forecast into a **calibrated range**, and compares methods by the **cost of the resulting order**.

Built on the public [Visuelle 2.0](https://humaticslab.github.io/forecasting/visuelle) dataset
(5,355 products, 110 shops, Italian fast fashion, 2016–2019). Runs on a CPU laptop: about 2 minutes
the first time (image embeddings), 35 seconds after that.

![Forecast error per method](reports/figures/wape_by_method.png)

## Key results (test season AW19, 1,019 new products)

- **Gradient boosting on pre-launch features is the most accurate**: WAPE 75.4 % vs 82.8 % for the
  naive "category average" baseline. It cuts the simulated ordering cost by **7.7 %** when an unsold
  unit and a missed sale cost the same, and by **12.0 %** when a missed sale costs twice as much.
- **It under-forecasts by 43 %** (trained on log sales, it predicts close to the median). A
  **Poisson-loss** version reduces the bias to −18 % and is the only method that still beats the
  baseline when missed sales cost 4x more (−4.7 %). The best model depends on the business cost.
- **Image analogues (CLIP + kNN), Chronos-Bolt and ARIMA / ETS / Croston do not beat the category
  average** on this data: an honest negative result.
- **Conformal prediction intervals are well calibrated overall** (80 % intervals contain 79.8–86.2 %
  of actual values), **but not in every category** (as low as 56 % for kimono dresses).

![Simulated ordering cost](reports/figures/cost_vs_baseline.png)

Full tables, interpretation and limitations: [docs/results.md](docs/results.md).

**Live demo** (Streamlit): pick a new product, see its photo, its analogues and every forecast with
its range. Available on request.

## Method

| Step | What | Why |
|---|---|---|
| Data | DuckDB + 5 business SQL queries (sales by category and season, markdown share, launch curve, early sell-through, store coverage) | Understand the business before modelling |
| Split | By season: train SS17–AW18, calibration SS19, test AW19, plus date cut-offs where collections overlap | Forecast the future from the past only; automatic **leakage checks** at every run |
| Baselines | Category average; ARIMA, ETS, Croston (statsforecast) on the category's demand, scaled to the launch curve | A new product has no history, so classical models work top-down |
| Cold start | CLIP ViT-B-32 image embeddings (cached), attributes, price, Google Trends before launch; kNN analogues; gradient boosting (log and Poisson loss) | Use only what is known before launch |
| Foundation model | Chronos-Bolt small, zero-shot, CPU, on category demand and on Google Trends | Test a pre-trained time-series model without training |
| Uncertainty | Split conformal prediction, 50 % and 80 %, weekly and 12-week total; coverage by category | Ranges with guaranteed average coverage, no distribution assumption |
| Evaluation | WAPE, MAE, bias, coverage; ordering cost with the newsvendor rule for 4 cost ratios; item x shop level for the paper | Accuracy alone does not pick the right order quantity |
| Tracking | MLflow (local SQLite): one run per method, with leakage warnings and git commit | Reproducible experiments |
| Demo | Streamlit app: a test product, its photo, its analogues, every forecast and its range | Show the result to a buyer |

![Example forecast](reports/figures/example_forecast.png)

*A typical test product (median error), not a hand-picked one.*

## Comparison with the dataset paper

The authors' image-based new-product model reaches WAPE **89.02** / MAE **0.99** per item and shop
([Skenderi et al., 2022](https://arxiv.org/abs/2204.06972)). At the same level, this project's best
model reaches WAPE **102.2** / MAE **1.17**. Most of the gap comes from spreading our product forecast
over shops with a simple rule: even with a *perfect* product forecast, that rule alone gives WAPE
**90.7**. The test sets also differ, so this is context, not a ranking.

## Limitations

- **Visuelle 2.0 has no size information**, so the planned per-size forecasts cannot be evaluated.
- Collections overlap in time: 102 products (≈2 %) are excluded by the date cut-offs, and 370
  calibration products are still on sale when the test season starts (flagged at every run).
- One test season only; default hyper-parameters (no tuning, so no selection on the test set).
- Data quirks handled: transparent photo backgrounds flattened onto white before CLIP, one corrupted image, returns (negative sales) clipped at 0, launch dates that
  differ by shop (first launch used).

## How to reproduce

Requires [uv](https://docs.astral.sh/uv/). Request the data through the form on the
[official page](https://humaticslab.github.io/forecasting/visuelle) and unzip it into `data/raw/visuelle2/`.

```bash
uv sync                                                        # Python 3.12 + locked dependencies
uv run pytest                                                  # 31 tests
uv run python -m fashion_coldstart.visuelle describe           # list the dataset files
uv run python -m fashion_coldstart.queries --data visuelle     # business SQL queries
uv run python -m fashion_coldstart.pipeline --data visuelle    # split, models, intervals, evaluation
uv run python -m fashion_coldstart.figures                     # README figures
uv run streamlit run app/streamlit_app.py                      # demo app
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db       # experiment tracking
```

Every command also accepts `--data synthetic` (a small fake dataset, meaningless numbers), which is
what the tests and the CI use.

## Repository structure

```
src/fashion_coldstart/
  visuelle.py      raw files -> 3 canonical tables (products, weekly sales, Google Trends)
  queries.py       DuckDB + business SQL queries
  split.py         season split, date cut-offs, leakage report
  models.py        category average, kNN analogues, gradient boosting
  ts_baselines.py  ARIMA, ETS, Croston (top-down)
  chronos_model.py Chronos-Bolt zero-shot
  embeddings.py    CLIP image embeddings (cached)
  conformal.py     split conformal intervals
  metrics.py       WAPE, MAE, bias, coverage, ordering cost
  pipeline.py      end-to-end experiment
  figures.py       README figures, drawn from the result files
app/               Streamlit app (full, local)
demo/              light app for the online demo, built by build_demo.py
tests/             31 pytest tests (CI: ruff + pytest on every push)
docs/              results and notes on the dataset paper
reports/           result tables and figures
```

## Data and citation

Visuelle 2.0 is published by its authors under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (licence of the
[official repository](https://github.com/HumaticsLAB/visuelle2.0-code)). The raw data is **not** included
in this repository. Changes made by this project: weekly sales added up over shops per product,
negative sales (returns) set to 0; forecasts and intervals are this project's own. Please cite the authors:

```bibtex
@InProceedings{Skenderi_2022_CVPR,
    author    = {Skenderi, Geri and Joppi, Christian and Denitto, Matteo and Scarpa, Berniero and Cristani, Marco},
    title     = {The Multi-Modal Universe of Fast-Fashion: The Visuelle 2.0 Benchmark},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2022},
    pages     = {2241-2246}
}
```

## Licence

- Code: [MIT](LICENSE).
- Visuelle 2.0 data and everything derived from it (result tables in `reports/`, figures, the app's
  forecasts): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial,
  credit to the dataset authors above.
