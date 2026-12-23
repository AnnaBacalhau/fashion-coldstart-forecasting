# Methods and development log

Record of the important points of this project's development, to serve as the basis for a future
article. Each entry gives the date, what was done and why.

---

## 2026-12-20 — Session 1: project creation (step 1 of 11)

### Context
- New empty folder `Documents/Github/Data Science projects/fashion-coldstart-forecasting`, `git init` (branch `main`).
- Goal: data science portfolio project for a **Junior Data Scientist** interview (demand and cold-start
  forecasting in fashion). Author: PhD in physics, learning the data science workflow.
- Development driven by an AI assistant (Claude Code, model Claude Opus 5.5) from natural-language
  instructions. Conversation in English, French/English translation of technical terms.
- Machine: MacBook Air, Apple M4, 16 GB RAM, no GPU, macOS (Darwin 25.6). Constraint: CPU only,
  under 30 minutes per step.
- Tools installed: uv 0.14.0 (official installer, in `~/.local/bin`). Not installed: Homebrew, GitHub CLI.

### Initial instruction (summary)
An 11-step plan written beforehand by the author (from a job description): repository setup;
DuckDB + 5 business SQL queries; time-based split by season; statsforecast baselines; cold-start
with CLIP embeddings + kNN analogues + gradient boosting; Chronos-Bolt zero-shot; conformal
prediction intervals; evaluation (WAPE, MAE, bias, coverage, business cost) and comparison with the
Visuelle 2.0 paper; MLflow; Streamlit app; final README. Rules: one step at a time with explanation
and approval; readable commented code; fixed seeds; no invented results; flag any data leakage.

### Decisions from the grilling session
- **Target:** forecast the first 12 weeks of sales of a new product, per product then per size, with
  calibrated 50 % and 80 % intervals. Business decision supported: how many units to order.
- **Data:** Visuelle 2.0 is obtained by the author through the official form; `data/` is git-ignored so
  the data is never pushed. No dataset licence was found on the official page (checked 2026-12-20).
  Terms of use confirmed by the author (2026-12-21): the only stated condition is *"If you use
  Visuelle 2.0, please cite our paper"* (Skenderi et al., CVPR Workshops 2022). Decision: cite the
  paper in the README and never redistribute the data, since no licence grants that right.
- **GitHub:** private repository, published by the author from VS Code after the first local commit.

### Step 1 decisions (and why)
- **`src/` layout** (`src/fashion_coldstart/`): tests run against the installed package, not against
  files that happen to be in the current folder; notebooks import the same code as the app.
- **uv + `pyproject.toml` + `uv.lock`:** one tool for Python version, virtual environment and
  dependencies; the lock file pins exact versions, so the CI and any reviewer get the same environment.
- **Python 3.12, not 3.13:** the libraries planned for steps 5–6 (torch, open_clip, chronos) have the
  most reliable wheels for 3.12.
- **Dependencies added step by step:** only `numpy` now; each new library is added in the step that
  needs it and justified here.
- **ruff** (lint + format) and **pytest**, both in a `dev` dependency group (not needed to run the code).
- **`config.py`:** single source for paths, seed (`SEED = 42`) and horizon (`HORIZON_WEEKS = 12`), so
  results are reproducible and nothing depends on the working directory.
- **GitHub Actions** (`.github/workflows/ci.yml`): `uv sync --locked`, `ruff check`,
  `ruff format --check`, `pytest` on each push to `main` and each pull request.
- **`data/raw`, `interim`, `processed`:** raw files are never modified; every transformation is
  reproducible from code.

### Explained: ruff, pytest and dev-only dependencies
Two code-quality tools: they do not make the project work, they check that it does.

**ruff: spelling and grammar checker for code.**
- *Linter* (*analyseur de code*): reads the code without running it and flags problems, such as an
  unused `import`, a variable used before it is defined (a future crash) or common pitfalls like a
  mutable default argument.
- *Formatter* (*formateur*): rewrites the layout only (spaces, line breaks, quotes, import order),
  never the behaviour, so every file looks as if one person wrote it.
- Commands: `uv run ruff check .` (lint), `uv run ruff format .` (format). Rules in `pyproject.toml`
  under `[tool.ruff]` (e.g. lines of at most 100 characters).

**pytest: the experiment that checks the code does what we expect.**
- A *unit test* (*test unitaire*) is a small function that calls one piece of code and checks the
  result with `assert`. If the result is wrong, the test fails immediately, like calibrating an
  instrument before trusting its measurements.
- Example: `test_set_seed_makes_random_draws_reproducible` in `tests/test_config.py` checks that fixing
  the seed gives the same random numbers twice, which enforces the reproducibility rule.
- Command: `uv run pytest` (session 1: `4 passed`). Later tests will guard critical properties, e.g.
  that no test product launches before a training product (no *data leakage* / *fuite de données*).

**Dev-only dependencies.**

| Type | Examples | Who needs it |
|---|---|---|
| Runtime (*exécution*) | `numpy`, later `duckdb`, `torch`… | anyone who runs the forecasts or the app |
| Development (*développement*) | `ruff`, `pytest` | only whoever writes or checks the code |

The forecasting code never imports ruff or pytest, so they sit in a separate group in
`pyproject.toml` (`[dependency-groups] dev`): running the app does not require installing them.

**Why it matters (interview):** GitHub Actions runs ruff and pytest on every push, which shows as a
green ✅ or red ❌ next to each commit. A recruiter sees the code is clean and tested without reading it:
*"Every change is linted and tested automatically in CI."*

### Next steps
- Author downloads Visuelle 2.0 into `data/raw/`.
- Step 2: read and describe the data structure, load it into DuckDB, write the 5 business queries.

---

## 2026-12-21 — Session 2: steps 2–10 built autonomously (branch `autonomous/steps-2-10`)

### Context
- The author was away (following from her phone via Claude Code Remote Control) and asked for
  steps 2–10 to be built without stopping for approval at each step. All work is on a separate
  branch, reviewed afterwards (`docs/review-steps-2-10.md`). Nothing pushed.
- The Visuelle 2.0 download failed (zip left at 0 bytes, 08:59). Consequence: **all code was
  developed and tested on a synthetic dataset**; no result on real data exists yet.
- Facts gathered: the paper (arXiv 2204.06972 v2) and the authors' code (`visuelle2.0-code`),
  summarised in `docs/visuelle2_paper_notes.md`.

### Architecture decision: canonical tables + one adapter
- All modelling code reads three standard tables (`schema.py`): products, sales (product x store
  x size x week since launch), gtrends. Only `visuelle.py` knows the raw file format.
- Why: the raw format could not be inspected; this isolates the risk to one module and lets the
  whole pipeline be tested on synthetic data with the same tables.
- `synthetic.py` creates a FAKE dataset (attributes drive sales, size curves per category,
  intermittent size-level counts). Its results are git-ignored so they can never be reported.

### Step 2 — DuckDB + 5 business queries (`queries.py`)
- DuckDB: in-process analytical SQL database, no server, queries pandas tables directly.
- Queries: sales by category x season; share of units sold at a discount; size curve per
  category; sell-through in weeks 1–2 (share of 12-week sales); store coverage per product.

### Step 3 — split by season (`split.py`)
- Seasons sorted chronologically: last = test, previous = calibration (for conformal intervals),
  older = train. A random split would leak the future.
- `leakage_report` checks: no product in two parts; earlier parts launch strictly before later
  parts; and a "soft leakage" warning when the 12-week sales window of earlier products overlaps
  the launch of later ones (shared calendar shocks). Printed and logged in MLflow at every run.

### Step 4 — baselines (`models.CategoryAverage`, `ts_baselines.py`)
- Category average: a new product sells like the mean past product of its category.
- ARIMA / ETS / Croston cannot run on a product without history. Choice: **top-down**
  (approche descendante): fit them on the category's weekly "sales per active product" series
  (calendar time, cut at the first launch being forecast → no leakage), then scale the category
  launch curve by forecast / historical mean. Croston runs on category x size series (intermittent).
- Bug found and fixed: weeks with no product on sale (between collections) were filled with 0,
  which made ETS forecast ~0. They are unknown demand, not zero demand → linear interpolation.

### Step 5 — cold start (`features.py`, `embeddings.py`, `models.py`)
- CLIP ViT-B-32 (open_clip, weights `laion2b_s34b_b79k`), computed once, cached in
  `data/processed/` (Parquet). Pre-launch features only: one-hot attributes, price, launch month,
  Google Trends level and recent change over the 52 weeks before release.
- kNN analogues: cosine similarity on [image embedding, attributes], k = 11 (as in the paper).
- Gradient boosting: one `HistGradientBoostingRegressor` per week on log(1+units); CLIP reduced
  by PCA to 16 dims; the kNN forecast is a feature, computed **leave-one-out** during training
  (otherwise each training product would be its own neighbour = leakage).

### Step 6 — Chronos-Bolt small, zero-shot, CPU (`chronos_model.py`)
- `chronos_category`: same input as ARIMA/ETS → fair foundation-vs-classical comparison.
- `chronos_trends`: Chronos forecasts the product's Google Trends (mean of its 3 attributes) for
  12 weeks; the relative change (capped 0.2–5x) scales the kNN analogue curve.

### Step 7 — conformal prediction (`conformal.py`)
- Split conformal: residuals of models trained on train, measured on the calibration season.
  Normalised scores |y − ŷ| / (ŷ + 1), one quantile per week, finite-sample correction.
- Applied to every method, weekly and on the 12-week total; coverage of 50 % and 80 % intervals
  measured on test, by category and by size. Unit test: coverage within ±4 points of nominal on
  exchangeable synthetic data.

### Step 8 — evaluation (`metrics.py`, `pipeline.py`)
- WAPE (same formula as the authors' code), MAE, bias, coverage; size level by allocating the
  product forecast with the train size curve of its category.
- Business cost: order = conformal quantile of the 12-week total at the newsvendor critical
  ratio c_stockout / (c_stockout + c_overstock); sensitivity for ratios 1:1, 1:2, 1:4, 2:1.
- Comparison with the paper: documented as **context only** (paper = item x shop level, 10 %
  most recent pairs; this project = product level, last season).

### Step 9 — MLflow (`tracking.py`)
- One run per method, params (seasons), metrics, leakage warnings and git commit as tags,
  result CSVs as artifacts. Recent MLflow refuses plain `./mlruns` folders → SQLite `mlflow.db`.

### Step 10 — Streamlit app (`app/streamlit_app.py`)
- Pick a test product: image, attributes, forecasts with 50/80 % bands vs actual, 12-week totals,
  6 analogues with images and similarity. Tested headlessly (Streamlit AppTest): no exception.

### Other decisions
- CI: CPU-only PyTorch wheels on Linux (`[tool.uv.sources]`), avoiding several GB of CUDA libraries.
- Tests: 28 (split/leakage, metrics by hand, conformal coverage, models, queries, size allocation).

### Next steps
- Get a complete download, run `python -m fashion_coldstart.visuelle describe`, fix the adapter.
- Run steps 2–10 on real data; check the leakage report, timings (< 30 min per step) and results.
- Add an item x shop evaluation for a fairer comparison with the paper.

---

## 2026-12-21 (afternoon) — Session 3: steps 2–10 run on the real data

### Data facts (checked on the files, not assumed)
- 5,355 products, 110 shops, 106,850 item-shop rows; `sales.csv` holds raw units (the authors'
  `stfore_*.csv` are the same rows divided by 53). Weekly discount and price in
  `price_discount_series.csv`. Google Trends for every category / color / fabric value.
- **No size information anywhere** → the per-size goal cannot be evaluated. Launch-curve query added.
- Same product launches on different dates in different shops (median spread 4 weeks) → product
  release = first launch. 3,386 negative weekly values (returns) clipped at 0.
- Seasons overlap at their edges → **date cut-offs** added to the season split (5 % quantile of the
  later part's launches); 102 products excluded. No hard leakage; soft overlap of 370 calibration
  products with the test start, flagged.
- One corrupted image (AI19/04442.png) → category-mean embedding; the app no longer crashes on it.

### Decisions taken after seeing the results (and why they are not cherry-picking)
- **Poisson gradient boosting added**, log version kept: the log target gave −41 % bias, a known
  retransformation effect. Both are reported; no hyper-parameter tuning on the test set.
- **Item x shop evaluation added** (product forecast split over its shops by past shop sales) so the
  comparison with the paper is at the same level. Still a different test set: context only.

### Results (details: docs/results.md)
- Best WAPE: gradient boosting 76.7 % vs category average 82.8 %; kNN, Chronos, ARIMA/ETS/Croston do
  not beat the category average.
- Business cost vs category average: −6.5 % (1:1), −11.7 % (1:2); at 1:4 only Poisson helps (−4.7 %).
- Conformal 80 % intervals: 80.5–86.2 % coverage overall, but as low as 59 % in some categories.
- Item x shop: best WAPE 103.6 / MAE 1.18 vs paper's image-based demand model 89.02 / 0.99.
- Runtime: 35 s for the pipeline, ≈75 s once for CLIP.

### Next steps
- Review by the author; Mondrian (per-category) conformal; step 11 README.

---

## 2026-12-21 (evening) — Session 4: final README, licence, repository review

- Step 11: final README for recruiters (results first, method table with the "why", limitations,
  reproduction); 3 figures generated from the result files by `figures.py` (example product chosen
  automatically as the median-error case, to avoid cherry-picking).
- MIT licence for the code (data not covered, not included).
- Branch `autonomous/steps-2-10` fast-forward merged into `main`.
- Repository review: removed unused empty folders (`notebooks/`, `data/interim/`); moved the personal
  review note (`docs/review-steps-2-10.md`) and the interview sheet to the git-ignored `private/`
  folder; fixed outdated sentences; corrected the runtime claim (≈2 min first run, 35 s after);
  added a CI badge.

### Licence of the data (decision of the author, 2026-12-21)
- The official repository `HumaticsLAB/visuelle2.0-code` carries a CC BY-NC-SA 4.0 licence
  (`LICENSE.txt`). The author confirmed it as the licence of the Visuelle 2.0 data.
- Consequences applied: attribution (authors, repository, paper, licence, changes made) shown at the
  top of the README and permanently in the Streamlit app (banner + sidebar); derived results shared
  under CC BY-NC-SA 4.0; code stays MIT; raw data still not included.

### Online demo (2026-12-21)
- Public repository = code and summary results only. A separate **private** repository
  (`fashion-coldstart-demo`, built by `build_demo.py`) holds the light app plus the subset of data it
  shows (1,019 test products, 1,689 analogues, 2,707 photos resized to 400 px, 54 MB), so the data
  cannot be downloaded from the public repository.
- Deployed on Streamlit Community Cloud from the private repository (Streamlit needed GitHub access to
  private repositories). Access restricted to invited viewers. Data credits and CC BY-NC-SA 4.0 shown
  in the app.

## 2026-12-23 — Session 5: CLIP background fix and the paper gap

### Context
While writing the didactic guide, the product photos were placed in a figure and appeared on black.
The Visuelle PNGs have a **transparent** background; `embeddings.py` opened them with
`.convert("RGB")`, which drops the alpha channel and paints the background black. CLIP therefore saw
every garment on a black square. (The online demo was not affected: `build_demo.py` already
composited the photos onto white.)

### Decisions
- **Fix**: `load_on_white()` flattens transparency onto white before CLIP (like a shop packshot).
  New cache file `clip_..._white.parquet`, so the black-background vectors can never be reused.
  New test `tests/test_embeddings.py` (transparent pixel → white).
- **Effect** (test AW19): gradient boosting WAPE 76.7 → 75.4 %, Poisson 80.9 → 79.7 %, kNN 92.5 →
  91.9 %, Chronos-trends 93.1 → 92.6 %; the four methods without images are identical, which confirms
  the change comes only from the photos. Cost saving of log boosting vs category average: 6.5 → 7.7 %
  (1:1), 11.7 → 12.0 % (1:2). No conclusion changed. Lesson: look at the data, not only its numbers.
- **Why our item × shop WAPE is worse than the paper's (102.2 vs 89.02)**: new diagnostic
  `prep.item_shop_split_check()` → `item_shop_split_check_visuelle.csv`. With a *perfect* product
  forecast, our shop split rule (past shop share) alone gives WAPE 90.7; even the real 12-week share
  of each shop gives 66.7 (1.14 units per item-shop-week, 39 % zeros). So most of the gap comes from
  the unlearned shop split, not from the product models.
- README, docs/results.md, figures and the demo data were regenerated.

### Session 5, continued: chart legend and product-by-product comparison

- **Chart fix.** In both apps a reader could not tell what the coloured bands meant. Now only one
  method's interval is shaded (chosen in the sidebar), each line and band is labelled, and a
  "How to read this chart" box explains it. Why: a chart without a key is not readable.
- **Product-by-product comparison** (`metrics.compare_by_product`). The user noticed that gradient
  boosting often looks the worst in the app. Averages hide this, so the pipeline now writes
  `method_shares_*.csv` (best / worst / too low, per method) and `error_by_sales_quarter_*.csv`.
  Result: boosting is the best on 41 % of products and the worst on 31 %; it halves the error on
  small sellers but misses the best sellers the most (−618 units). Every method under-forecasts
  hits. Added to `docs/results.md`, the guide (finding 6) and the interview sheet.
