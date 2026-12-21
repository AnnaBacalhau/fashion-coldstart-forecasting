# Review: steps 2–10 (built on 21 December 2026, while you were away)

Branch: `autonomous/steps-2-10`. Nothing is pushed or merged. Read this, then decide step by step.

## Update 21 Dec, afternoon: steps 2–10 now run on the real data

- Data checked file by file (`python -m fashion_coldstart.visuelle describe`); the adapter was rewritten
  for the real files. **Results: `docs/results.md`.**
- ⚠️ **No size information in Visuelle 2.0** (no file has sizes). The "per size" goal cannot be evaluated.
  The size-curve query was kept (it works on data with sizes) and a **launch-curve** query was added.
- ⚠️ **Seasons overlap in time** (a few products launch very late or very early): the split now also uses
  **date cut-offs**; 102 products (≈2 %) are excluded, counted at every run.
- New after seeing the data: a **Poisson** version of gradient boosting (the log version under-forecasts
  by 41 %), and an **item x shop** evaluation to compare with the paper.
- Data quirks handled: 1 corrupted image (replaced by its category's mean embedding), 3,386 negative
  weekly sales (returns) clipped at 0, launch dates that differ by shop (first launch used).
- Everything runs in 35 s, plus ≈75 s once for the CLIP embeddings: far below 30 min per step.
- **Step 11 (final README)** is not done yet.

## How to check everything in 3 commands

```bash
uv run pytest                                                    # 28 tests
uv run python -m fashion_coldstart.pipeline --data synthetic     # whole pipeline on fake data (~30 s)
uv run streamlit run app/streamlit_app.py                        # the demo app
```

When the data is in `data/raw/visuelle2/`:

```bash
uv run python -m fashion_coldstart.visuelle describe             # step 2: list real files and columns
uv run python -m fashion_coldstart.queries --data visuelle       # step 2: the 5 business queries
uv run python -m fashion_coldstart.pipeline --data visuelle      # steps 3-9
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db         # step 9: browse the runs
```

## Step by step: what, why, and what to check

### Step 2 — DuckDB and business queries · `queries.py`
- **What**: the data goes into DuckDB, an embedded analytical database (*base de données analytique
  embarquée*), and 5 SQL queries answer business questions: sales by category and season, share sold
  at a discount (*démarque*), size curve (*courbe de tailles*), sell-through (*taux d'écoulement*) in
  weeks 1–2, store coverage.
- **Why DuckDB**: SQL is expected in a data job; DuckDB needs no server and is fast on a laptop.
- **Check**: do these 5 questions match the job description? Any to add?

### Step 3 — split by season · `split.py`
- **What**: oldest seasons = train, next-to-last = calibration, last = test.
- **Why**: in real life a buyer forecasts a new collection from past collections only. A random
  split would leak the future (*fuite de données*).
- **Leakage checks** (printed and logged at every run): no product in two parts; earlier parts launch
  before later ones; a "soft leakage" warning when the 12 sales weeks of older products overlap the
  launch of newer ones (they share the same calendar weeks, e.g. a heat wave).
- **Check on real data**: read the warnings printed by the pipeline.

### Step 4 — baselines · `models.CategoryAverage`, `ts_baselines.py`
- **Category average**: a new product sells like the average past product of its category.
- **ARIMA, ETS, Croston**: they need a history, which a new product does not have. My choice:
  **top-down** (*approche descendante*). They forecast the category's weekly demand, and that trend
  rescales the category's average launch curve. Croston (*demande intermittente*, many zero weeks)
  runs per category x size.
- **Bug I found and fixed**: weeks between two collections were set to 0 sales, so ETS predicted
  almost 0. "No product on sale" is unknown demand, not zero demand → interpolated.
- **To discuss**: is top-down the reading of "baselines with statsforecast" that you want? The other
  option is the paper's task (observe 2 weeks, forecast 10), which is no longer cold start.

### Step 5 — cold start · `features.py`, `embeddings.py`, `models.py`
- **CLIP** turns each photo into 512 numbers (*plongement / embedding*); similar garments get close
  vectors. Computed once, cached in `data/processed/`.
- **kNN analogues** (*produits analogues*): mean curve of the 11 most similar past products
  (image + attributes). k = 11 as in the paper.
- **Gradient boosting** (*boosting de gradient*): one model per week, features known before launch
  only (attributes, price, month, Google Trends of the 52 weeks before launch, CLIP compressed by PCA,
  kNN forecast). The kNN feature is computed **leave-one-out** in training, otherwise each product
  would be its own neighbour (leakage).

### Step 6 — Chronos-Bolt · `chronos_model.py`
- **What**: a foundation model (*modèle de fondation*) for time series, used zero-shot
  (*sans entraînement*), small version, CPU.
- Two uses: (1) on the same category series as ARIMA/ETS, for a fair comparison; (2) on the product's
  Google Trends, whose forecast change rescales the analogues' curve.
- **To discuss**: (2) is my interpretation of "using the analogues' curve and Google Trends".

### Step 7 — conformal prediction · `conformal.py`
- **What**: intervals (*intervalles de prédiction*) sized from the errors made on the calibration
  season. No assumption about the error distribution.
- Intervals per week and for the 12-week total, 50 % and 80 %, for every method. Coverage
  (*taux de couverture*) measured on test, by category and by size.
- **Test**: on data where calibration and test come from the same process, coverage is within
  ±4 points of 50 % and 80 %.

### Step 8 — evaluation · `metrics.py`, `pipeline.py`
- WAPE (same formula as the authors), MAE, bias (*biais*), coverage.
- **Business cost**: ordering quantity = the quantile that minimises cost given the cost ratio
  (the "newsvendor" rule, *problème du vendeur de journaux*). Default ratio 1:1, plus 1:2, 1:4, 2:1.
- **Comparison with the paper**: their numbers are in `docs/visuelle2_paper_notes.md`. ⚠️ They work
  per item x shop, we work per product, and the splits differ: numbers are context, not a ranking.

### Step 9 — MLflow · `tracking.py`
- One run per method: parameters, metrics, leakage warnings, git commit, result files.
- Recent MLflow no longer accepts plain folders → a SQLite file `mlflow.db` (git-ignored).

### Step 10 — Streamlit app · `app/streamlit_app.py`
- Pick a test product: photo, attributes, every method's forecast with its 50/80 % band against the
  actual sales, 12-week totals, and the 6 most similar past products with their photos.
- Shows a clear "SYNTHETIC data" warning when run on fake data.

## Decisions waiting for you
1. Steps 4 and 6: are my interpretations OK (top-down baselines, Chronos on trends)?
2. Business cost ratio: keep 1:1 as the headline, with the sensitivity table?
3. Sizes: drop the "per size" goal from the README, or present it as "method ready, data missing"?
4. Per-category (Mondrian) conformal intervals, to fix under-covered categories: add it?
5. The committed `reports/results/queries/*_visuelle.csv` are category-level aggregates: OK to
   publish, or keep them local?
6. Code licence (MIT recommended).
