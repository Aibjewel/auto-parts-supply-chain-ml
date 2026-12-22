"""Run the order-risk case study and write aggregate results. No network required."""
import argparse
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from simulate_orders import MAX_LATE_DAYS, MAX_PROMISED_DAYS, SEED, simulate_orders

ROOT = Path(__file__).resolve().parent
CATEGORICAL = ["part_family", "destination_plant", "distance_band", "order_quarter"]
NUMERIC = ["log_quantity", "priority_order", "promised_lead_days"]
MAX_RECEIPT_DAYS = MAX_PROMISED_DAYS + MAX_LATE_DAYS
PURGE_DAYS = 60
REVIEW_PERCENT = 20
VALIDATION_START = pd.Timestamp("2024-01-01")
TEST_START = pd.Timestamp("2025-01-01")
TEST_END = pd.Timestamp("2026-01-01")
OUTCOME_AS_OF = TEST_END + pd.Timedelta(days=PURGE_DAYS)


def features(orders, include_supplier=True):
    """Build an explicit allowlist; identifier is a category only for known suppliers."""
    frame = orders[["part_family", "destination_plant", "distance_band",
                    "priority_order", "promised_lead_days"]].copy()
    frame["order_quarter"] = orders["order_date"].dt.quarter.astype(str)
    frame["log_quantity"] = np.log1p(orders["order_quantity"])
    if include_supplier:
        frame["supplier_id"] = orders["supplier_id"]
    return frame


def make_splits(orders):
    """Leave enough time for prior-period labels to clear before the next period."""
    gap = pd.Timedelta(days=PURGE_DAYS)
    known = orders["received_date"].notna() & orders["promised_date"].notna()
    placed, received = orders["order_date"], orders["received_date"]
    return {
        "train": orders.loc[known & (placed < VALIDATION_START - gap)
                            & (received < VALIDATION_START)].copy(),
        "validation": orders.loc[known & (placed >= VALIDATION_START)
                                 & (placed < TEST_START - gap) & (received < TEST_START)].copy(),
        "test": orders.loc[known & (placed >= TEST_START) & (placed < TEST_END)
                           & (received < OUTCOME_AS_OF)].copy(),
    }


def weekly_queue(orders, scores):
    """Rank Monday–Sunday order cohorts separately. Break ties by ascending order ID."""
    queue = orders[["order_id", "order_date", "late"]].copy()
    queue["week_start"] = queue["order_date"].dt.to_period("W-SUN").dt.start_time
    queue["score"] = np.asarray(scores)
    queue = queue.sort_values(["week_start", "score", "order_id"], ascending=[True, False, True])
    groups = queue.groupby("week_start", sort=False)
    limit = groups["order_id"].transform("size") * REVIEW_PERCENT // 100
    queue["flagged"] = groups.cumcount() < limit
    return queue


def planner_score(orders):
    """Flag tight promises vs a simple lane rule; lane estimates are fixed, not fit."""
    typical_days = orders["distance_band"].map({"Local": 8, "Regional": 12, "Long haul": 16})
    return typical_days - orders["promised_lead_days"]


def model_pipeline(name, include_supplier=True):
    category = CATEGORICAL + (["supplier_id"] if include_supplier else [])
    preprocess = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), category),
        ("numeric", StandardScaler(), NUMERIC),
    ])
    if name == "Logistic regression":
        estimator = LogisticRegression(max_iter=1000)
    elif name == "Random forest":
        estimator = RandomForestClassifier(n_estimators=160, max_depth=10, min_samples_leaf=24,
                                           random_state=SEED, n_jobs=1)
    else:
        raise ValueError(f"unknown model: {name}")
    return make_pipeline(preprocess, estimator)


def fit_model(name, train, include_supplier=True):
    model = model_pipeline(name, include_supplier)
    return model.fit(features(train, include_supplier), train["late"])


def predict(model, orders, include_supplier=True):
    return model.predict_proba(features(orders, include_supplier))[:, 1]


def evaluate(orders, scores):
    chosen = weekly_queue(orders, scores)
    n = len(chosen)
    late = int(chosen["late"].sum())
    flagged = int(chosen["flagged"].sum())
    found = int(chosen.loc[chosen["flagged"], "late"].sum())
    return {
        "lines": n, "late_lines": late, "late_rate": late / n,
        "average_precision": average_precision_score(orders["late"], scores),
        "roc_auc": roc_auc_score(orders["late"], scores),
        "reviewed": flagged, "late_found": found,
        "precision_at_quota": found / flagged if flagged else 0,
        "recall_at_quota": found / late,
    }


def reconcile_sql(orders):
    path = ROOT / "sql" / "on_time_delivery.sql"
    export = orders[["order_date", "supplier_id", "promised_date", "received_date"]].copy()
    for col in ["order_date", "promised_date", "received_date"]:
        export[col] = export[col].dt.strftime("%Y-%m-%d")
    with sqlite3.connect(":memory:") as conn:
        export.to_sql("orders", conn, index=False)
        sql = pd.read_sql_query(path.read_text(encoding="utf-8"), conn)
    known = orders["received_date"].notna()
    py = (orders.assign(order_month=orders["order_date"].dt.strftime("%Y-%m"),
                        unknown_lines=(~known).astype(int),
                        on_time_lines=(known & (orders["received_date"] <= orders["promised_date"])).astype(int),
                        late_lines=(known & (orders["received_date"] > orders["promised_date"])).astype(int))
          .groupby(["order_month", "supplier_id"], as_index=False, sort=True)
          .agg(order_lines=("order_id", "size"), unknown_lines=("unknown_lines", "sum"),
               on_time_lines=("on_time_lines", "sum"), late_lines=("late_lines", "sum")))
    denom = py["order_lines"] - py["unknown_lines"]
    py["on_time_rate"] = py["on_time_lines"] / denom.where(denom > 0)
    pd.testing.assert_frame_equal(sql, py)
    assert int(sql["order_lines"].sum()) == len(orders)
    assert (sql["order_lines"] == sql["on_time_lines"] + sql["late_lines"] + sql["unknown_lines"]).all()
    return sql


def part_results(orders, scores):
    queue = weekly_queue(orders, scores).set_index("order_id")
    frame = orders.set_index("order_id")[["part_family", "late"]].join(queue["flagged"])
    frame["found"] = frame["late"] * frame["flagged"]
    summary = (frame.groupby("part_family", as_index=False)
               .agg(lines=("late", "size"), late_lines=("late", "sum"),
                    reviewed=("flagged", "sum"), late_found=("found", "sum")))
    summary["late_rate"] = summary["late_lines"] / summary["lines"]
    summary["recall_at_quota"] = summary["late_found"] / summary["late_lines"]
    return summary.sort_values("recall_at_quota", ascending=False)


def chart(test_metrics, selected, path):
    names = ["Constant score", "Planner rule", "Logistic regression", "Random forest"]
    values = test_metrics.set_index("method").loc[names, "late_found"]
    reviewed = int(test_metrics["reviewed"].iloc[0])
    fig, ax = plt.subplots(figsize=(8.8, 4.2), layout="constrained")
    colors = ["#127B76" if name == selected else "#8899AA" for name in names]
    bars = ax.barh(names, values, color=colors, height=.58)
    ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=6, fontsize=11)
    ax.set_xlim(0, max(values) * 1.18)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.22)
    for edge in ("top", "right", "left"):
        ax.spines[edge].set_visible(False)
    ax.set_title(f"Which ranking finds more late orders?\n2025 synthetic test; {reviewed:,} lines reviewed per method",
                 loc="left", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Eventual late lines found at the same weekly review budget")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    orders = simulate_orders()
    splits = make_splits(orders)
    train = splits["train"]
    evaluation = {key: splits[key] for key in ("validation", "test")}
    models = ["Logistic regression", "Random forest"]

    # Choose using validation only; no refit and no test-driven tuning.
    fitted = {name: fit_model(name, train) for name in models}
    predictions = {name: {"validation": predict(model, splits["validation"])}
                   for name, model in fitted.items()}
    selected = max(models, key=lambda name: average_precision_score(
        splits["validation"]["late"], predictions[name]["validation"]))
    for name in models:
        predictions[name]["test"] = predict(fitted[name], splits["test"])
    predictions["Constant score"] = {key: np.full(len(frame), train["late"].mean())
                                     for key, frame in evaluation.items()}
    predictions["Planner rule"] = {key: planner_score(frame) for key, frame in evaluation.items()}
    sensitivity = selected + " (no supplier ID)"
    sensitivity_model = fit_model(selected, train, include_supplier=False)
    predictions[sensitivity] = {key: predict(sensitivity_model, frame, include_supplier=False)
                                for key, frame in evaluation.items()}

    rows = [{"split": split, "method": name, "selected": name == selected, **evaluate(frame, values[split])}
            for split, frame in evaluation.items() for name, values in predictions.items()]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "model_metrics.csv", index=False, float_format="%.6f")
    part_results(splits["test"], predictions[selected]["test"]).to_csv(
        out / "test_by_part_family.csv", index=False, float_format="%.6f")
    reconcile_sql(orders).to_csv(out / "on_time_by_month_supplier.csv", index=False, float_format="%.6f")
    pd.DataFrame([{"split": key, "lines": len(frame), "first_order": frame["order_date"].min().date(),
                   "last_order": frame["order_date"].max().date(), "late_rate": frame["late"].mean()}
                  for key, frame in splits.items()]).to_csv(out / "splits.csv", index=False, float_format="%.6f")
    chart(metrics[metrics["split"] == "test"], selected, out / "late_lines_found.png")
    print(f"Selected by validation average precision: {selected}")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    run(parser.parse_args().out)
