# Fashion cold-start sales forecasting

Forecasting the first 12 weeks of sales of a **new fashion product that has no sales history**
(*cold-start* forecasting), per product and then per size, with **calibrated prediction intervals**.

> **Status:** work in progress. Steps 1–10 are implemented and tested on a synthetic dataset;
> they have not yet been run on Visuelle 2.0. No results yet: this README will only report
> numbers produced by the code in this repository, on the real data.

## Problem

Before a season, a fashion buyer must decide how many units of a new garment to order.
The garment has never been sold, so classic time-series models have nothing to learn from.
This project predicts its sales from what *is* known before launch: its image, its attributes,
the sales of similar past products (analogues) and Google Trends signals. It then turns the
forecast into a range and compares methods by a simulated business cost (overstock vs. stock-out).

## Data

[Visuelle 2.0](https://humaticslab.github.io/forecasting/visuelle) (HumaticsLab, University of Verona):
5,355 products of the Italian fast-fashion company Nuna Lie, 6 seasons (2017–2019), with images,
tags, sales per shop, prices and discounts, Google Trends and weather data.

The dataset is **not included** in this repository. Request it through the form on the official page,
then extract it into `data/raw/`. The whole `data/` folder is git-ignored.

**Terms of use.** The official page gives no formal licence; its only stated condition is:
*"If you use Visuelle 2.0, please cite our paper."* This repository therefore cites the paper and
does not redistribute any data file. Please cite the authors if you use the data:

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

## Planned method

| Step | Content |
|---|---|
| 1 | Repository, uv, ruff, pytest, GitHub Actions ✅ |
| 2 | DuckDB loading and 5 business SQL queries 🧪 |
| 3 | Time-based train/test split by season 🧪 |
| 4 | Baselines (statsforecast ARIMA, ETS, Croston; category average) 🧪 |
| 5 | Cold-start: CLIP image embeddings, attributes, kNN analogues, gradient boosting 🧪 |
| 6 | Chronos-Bolt (small, CPU, zero-shot) 🧪 |
| 7 | Conformal prediction intervals (50 % and 80 %), coverage by category and size 🧪 |
| 8 | Evaluation: WAPE, MAE, bias, coverage, business cost; comparison with the paper 🧪 |
| 9 | MLflow experiment tracking (local) 🧪 |
| 10 | Streamlit demo app 🧪 |
| 11 | Final README: results, limitations |

🧪 = implemented and tested on synthetic data, not yet run on the real data.

Everything runs on a CPU laptop (MacBook Air, no GPU), under 30 minutes per step.

## Repository structure

```
fashion-coldstart-forecasting/
├── src/fashion_coldstart/   # Python package: all reusable code
│   ├── config.py            # paths, random seed, forecast horizon
│   ├── schema.py            # the 3 canonical tables
│   ├── visuelle.py          # raw Visuelle 2.0 files -> canonical tables
│   ├── queries.py           # DuckDB + business SQL queries
│   ├── split.py             # season split + leakage checks
│   ├── models.py, ts_baselines.py, chronos_model.py   # forecasters
│   ├── conformal.py         # prediction intervals
│   ├── metrics.py           # WAPE, MAE, bias, coverage, business cost
│   ├── pipeline.py          # end-to-end experiment
│   └── tracking.py          # MLflow
├── app/streamlit_app.py     # demo app
├── docs/                    # paper notes, review notes
├── tests/                   # pytest tests
├── notebooks/               # exploration and reports (they import from src/)
├── data/                    # git-ignored
│   ├── raw/                 # original Visuelle 2.0 files, never modified
│   ├── interim/             # cleaned tables
│   └── processed/           # model-ready features (e.g. cached embeddings)
├── reports/figures/         # figures for the README
├── .github/workflows/ci.yml # lint + tests on every push
└── pyproject.toml           # dependencies and tool settings (uv)
```

## How to reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                    # creates .venv with Python 3.12 and the exact locked versions
uv run ruff check .        # lint
uv run pytest              # tests

uv run python -m fashion_coldstart.visuelle describe          # list the dataset files
uv run python -m fashion_coldstart.queries --data visuelle    # 5 business SQL queries
uv run python -m fashion_coldstart.pipeline --data visuelle   # split, models, intervals, evaluation
uv run streamlit run app/streamlit_app.py                     # demo app
```

Use `--data synthetic` to try everything on a small fake dataset (meaningless numbers).

## Licence

Code licence: to be chosen. The Visuelle 2.0 data belongs to its authors and is not redistributed here.
