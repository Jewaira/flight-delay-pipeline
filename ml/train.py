"""Train and evaluate the flight-delay model.

Usage:
    python -m ml.train                 # train on all but the latest month, test on the latest

Writes:
    models/delay_model_<feature_set>.joblib   the trained models
    models/rate_tables.joblib                 historical rates the models were trained with
    models/metrics.json                       every number below, for CI and the dashboard
    models/RESULTS.md                         the results table for the README
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ml.features import (CATEGORICAL, FEATURE_SETS, TARGET, apply_rates, load_flights,
                         rate_tables, time_split, to_matrix)
from pipeline.load import database_url

OUT = Path("models")

PARAMS = dict(
    n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    verbose=-1, random_state=42,
)


def evaluate(y: np.ndarray, p: np.ndarray, top_share: float = 0.10) -> dict:
    """Metrics that suit a rare event (~1 in 5 flights is late):

    roc_auc   - how well the model ranks late flights above on-time ones (0.5 = random)
    pr_auc    - average precision; compare against the late rate, which is what random scores
    brier     - accuracy of the probabilities themselves (lower is better)
    top10_precision / lift - of the 10% of flights flagged riskiest, how many really were late,
                and how many times better than picking flights at random
    """
    k = max(1, int(len(p) * top_share))
    top = np.argsort(-p)[:k]
    base = y.mean()
    prec = y[top].mean()
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "top10_precision": round(float(prec), 4),
        "top10_lift": round(float(prec / base), 2) if base else None,
    }


def train_and_evaluate(df: pd.DataFrame, test_months: int = 1) -> tuple[dict, dict]:
    train, test = time_split(df, test_months)
    tables = rate_tables(train)
    train, test = apply_rates(train, tables), apply_rates(test, tables)
    y_tr = train[TARGET].astype(int).to_numpy()
    y_te = test[TARGET].astype(int).to_numpy()

    results = {
        "train_months": sorted(str(m) for m in train["flight_month"].unique()),
        "test_months": sorted(str(m) for m in test["flight_month"].unique()),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_late_rate": round(float(y_te.mean()), 4),
        "models": {},
    }

    # Baseline 1: everyone gets the same probability. Any model must beat this.
    results["models"]["baseline_constant"] = evaluate(y_te, np.full(len(y_te), y_tr.mean()))
    # Baseline 2: the simple rule a human analyst would use first - this route's historical late rate.
    results["models"]["baseline_route_history"] = evaluate(y_te, test["route_late_rate"].to_numpy())

    models = {}
    for name in FEATURE_SETS:
        X_tr, X_te = to_matrix(train, name), to_matrix(test, name)
        model = lgb.LGBMClassifier(**PARAMS)
        model.fit(X_tr, y_tr, categorical_feature=CATEGORICAL)
        p = model.predict_proba(X_te)[:, 1]
        metrics = evaluate(y_te, p)
        importance = pd.Series(model.booster_.feature_importance("gain"), index=X_tr.columns)
        metrics["top_features"] = (importance / importance.sum()).sort_values(ascending=False) \
            .head(5).round(3).to_dict()
        results["models"][f"lightgbm_{name}"] = metrics
        models[name] = model
    models["rate_tables"] = tables
    return results, models


def results_table(results: dict) -> str:
    rows = ["| Model | ROC AUC | PR AUC | Brier | Precision in top 10% | Lift |",
            "|---|---|---|---|---|---|"]
    for name, m in results["models"].items():
        rows.append(f"| {name} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} | {m['brier']:.4f} | "
                    f"{100 * m['top10_precision']:.1f}% | {m['top10_lift']}x |")
    head = (f"Trained on {', '.join(results['train_months'])} ({results['train_rows']:,} flights); "
            f"tested on {', '.join(results['test_months'])} ({results['test_rows']:,} flights, "
            f"{100 * results['test_late_rate']:.1f}% late).\n\n")
    return head + "\n".join(rows) + "\n"


def main() -> None:
    with psycopg.connect(database_url()) as conn:
        df = load_flights(conn)
    results, models = train_and_evaluate(df)
    OUT.mkdir(exist_ok=True)
    tables = models.pop("rate_tables")
    joblib.dump(tables, OUT / "rate_tables.joblib")
    for name, model in models.items():
        joblib.dump(model, OUT / f"delay_model_{name}.joblib")
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    table = results_table(results)
    (OUT / "RESULTS.md").write_text(table)
    print(table)
    for name in FEATURE_SETS:
        print(f"top features ({name}):", results["models"][f"lightgbm_{name}"]["top_features"])


if __name__ == "__main__":
    main()
