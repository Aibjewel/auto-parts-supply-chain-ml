"""Produce fictional automotive parts orders; no company or customer records."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MAX_PROMISED_DAYS = 32
MAX_LATE_DAYS = 24
SEED = 42


def simulate_orders(n=24_000, seed=SEED):
    rng = np.random.default_rng(seed)
    starting_day = pd.Timestamp("2022-01-01")
    age_days = rng.integers(0, 1461, n)
    order_day = starting_day + pd.to_timedelta(age_days, unit="D")
    supplier = rng.integers(0, 24, n)
    part = rng.choice(
        ["Fastener", "Brake assembly", "Wiring harness", "Seal", "Sensor", "Molded trim"],
        size=n, p=[0.22, 0.13, 0.18, 0.18, 0.13, 0.16],
    )
    plants = rng.choice(["Plant A", "Plant B", "Plant C"], size=n, p=[0.48, 0.32, 0.20])
    distance = rng.choice(["Local", "Regional", "Long haul"], size=n, p=[0.29, 0.48, 0.23])
    qty = np.clip(np.rint(rng.lognormal(4.7, 0.95, n)).astype(int), 5, 2600)
    priority = rng.random(n) < 0.17
    promise = np.clip(
        9 + 4 * (distance == "Regional") + 8 * (distance == "Long haul")
        + 3 * (part == "Wiring harness") + 2 * (part == "Sensor")
        - 3 * priority + rng.integers(-4, 6, n), 3, MAX_PROMISED_DAYS,
    )
    # Unobserved supplier reliability/shift + noisy production and transport time.
    # These are simulation parameters, not columns available at purchase order placement.
    supplier_effect = rng.normal(0, 1.6, 24)[supplier]
    rush = np.array(order_day.month.isin([10, 11, 12]), dtype=int)
    network_shift = (age_days > 1150) * 1.3 + ((age_days > 1230) & (supplier % 7 == 0)) * 2
    lead = (
        4.5 + 4.5 * (distance == "Regional") + 8 * (distance == "Long haul")
        + 4.0 * (part == "Wiring harness") + 2.0 * (part == "Sensor")
        + (np.log1p(qty) - 4.5) * 1.5 - 1.0 * priority
        + 1.0 * rush + 1.0 * (plants == "Plant C") + supplier_effect + network_shift
        + rng.normal(0, 3.6, n) + np.where(rng.random(n) < 0.08, rng.poisson(7, n), 0)
    )
    actual = np.clip(np.rint(lead).astype(int), 1, promise + MAX_LATE_DAYS)
    frame = pd.DataFrame({
        "order_id": np.arange(1, n + 1), "order_date": order_day,
        "supplier_id": [f"SUP-{s+1:02d}" for s in supplier],
        "part_family": part, "destination_plant": plants, "distance_band": distance,
        "order_quantity": qty, "priority_order": priority.astype(int),
        "promised_lead_days": promise, "promised_date": order_day + pd.to_timedelta(promise, unit="D"),
        "received_date": order_day + pd.to_timedelta(actual, unit="D"), "late": (actual > promise).astype(int),
    })
    return frame.sort_values(["order_date", "order_id"], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=24_000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    simulate_orders(args.rows, args.seed).to_csv(args.out, index=False)
