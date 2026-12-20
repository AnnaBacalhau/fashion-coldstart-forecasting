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
  the data is never pushed. No dataset licence was found on the official page (checked 2026-12-20):
  the data is treated as not redistributable, and the paper is cited.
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

### Next steps
- Author downloads Visuelle 2.0 into `data/raw/`.
- Step 2: read and describe the data structure, load it into DuckDB, write the 5 business queries.
