"""Step 9 - Experiment tracking with MLflow (suivi des expériences), stored locally.

Run metadata goes to a SQLite file (mlflow.db), artifacts to ./mlartifacts
(recent MLflow versions no longer support plain ./mlruns folders).

One MLflow run per method, grouped in an experiment per dataset, with:
- parameters: seasons of each split part, method name
- metrics: WAPE, MAE, bias, coverage...
- artifacts: the result CSV files
- tags: leakage warnings, git commit

View them with:  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   then open http://127.0.0.1:5000
"""

import subprocess

import mlflow

from fashion_coldstart.config import ROOT_DIR


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT_DIR, text=True
        ).strip()
    except Exception:
        return "unknown"


def log_runs(data, split, metrics, timings, leaks, results_dir) -> None:
    mlflow.set_tracking_uri(f"sqlite:///{ROOT_DIR / 'mlflow.db'}")
    name = f"coldstart-{data}"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT_DIR / "mlartifacts").as_uri())
    mlflow.set_experiment(name)
    commit = _git_commit()
    for row in metrics.to_dict("records"):
        name = row.pop("method")
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "method": name,
                    "train_seasons": ",".join(split.train_seasons),
                    "calib_seasons": ",".join(split.calib_seasons),
                    "test_seasons": ",".join(split.test_seasons),
                }
            )
            mlflow.log_metrics({k.replace("%", "pct"): float(v) for k, v in row.items()})
            mlflow.set_tags({"git_commit": commit, "leakage_warnings": " | ".join(leaks) or "none"})
            mlflow.log_artifacts(str(results_dir), artifact_path="results")
    print(f"  MLflow: {len(metrics)} runs logged (experiment coldstart-{data})")
