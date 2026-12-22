import unittest

import pandas as pd

from analyze import (
    CATEGORICAL, NUMERIC, MAX_RECEIPT_DAYS, OUTCOME_AS_OF, PURGE_DAYS, TEST_START,
    VALIDATION_START, features, make_splits, reconcile_sql, weekly_queue,
)
from simulate_orders import simulate_orders


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orders = simulate_orders()

    def test_generator_reproducible(self):
        pd.testing.assert_frame_equal(simulate_orders(), self.orders)
        self.assertEqual(len(self.orders), 24_000)
        self.assertEqual(self.orders["supplier_id"].nunique(), 24)
        self.assertTrue(self.orders["order_id"].is_unique)

    def test_dates_and_label(self):
        df = self.orders
        self.assertTrue((df["late"] == (df["received_date"] > df["promised_date"])).all())
        self.assertTrue((df["received_date"] > df["order_date"]).all())
        self.assertTrue((df["received_date"] - df["order_date"]).dt.days.le(MAX_RECEIPT_DAYS).all())
        self.assertTrue((df["promised_date"] - df["order_date"]).dt.days.eq(df["promised_lead_days"]).all())

    def test_feature_allowlist(self):
        original = features(self.orders)
        self.assertEqual(set(original.columns), set(CATEGORICAL + NUMERIC + ["supplier_id"]))
        perturbed = self.orders.assign(late=0, received_date=pd.NaT, promised_date=pd.NaT, order_id=-1)
        pd.testing.assert_frame_equal(features(perturbed), original)
        self.assertNotIn("supplier_id", features(self.orders, include_supplier=False))

    def test_splits_follow_label_maturity(self):
        splits = make_splits(self.orders)
        gap = pd.Timedelta(days=PURGE_DAYS)
        for key, frame in splits.items():
            self.assertGreater(len(frame), 0, key)
        for old, new, boundary in [
            ("train", "validation", VALIDATION_START), ("validation", "test", TEST_START)
        ]:
            self.assertLess(splits[old]["order_date"].max(), boundary - gap)
            self.assertLess(splits[old]["received_date"].max(), boundary)
            self.assertGreaterEqual(splits[new]["order_date"].min(), boundary)
            self.assertTrue(set(splits[old]["order_id"]).isdisjoint(splits[new]["order_id"]))
        self.assertLess(splits["test"]["received_date"].max(), OUTCOME_AS_OF)

    def test_queue_honors_weekly_quota_and_breaks_score_ties_by_id(self):
        ids = list("BACDEFGHIJ")
        batch = pd.DataFrame({
            "order_id": ids,
            "order_date": pd.to_datetime(["2025-01-06"] * 5 + ["2025-01-13"] * 5),
            "late": [int(x in "ACFH") for x in ids],
        })
        scores = [.99, .99, .88, .80, .70, .40, .30, .20, .10, .05]
        selected = weekly_queue(batch, scores).query("flagged")
        self.assertEqual(selected["order_id"].tolist(), ["A", "F"])
        self.assertEqual(int(selected["late"].sum()), 2)

    def test_sql_reconciliation_includes_missing_receipt(self):
        sample = self.orders.head(10).copy()
        sample.loc[sample.index[0], "received_date"] = pd.NaT
        totals = reconcile_sql(sample)
        self.assertEqual(int(totals["unknown_lines"].sum()), 1)
        self.assertEqual(int(totals["order_lines"].sum()), 10)
        row_id = sample.iloc[0]["order_id"]
        included = make_splits(sample)
        self.assertFalse(any(row_id in set(frame["order_id"]) for frame in included.values()))

    def test_due_date_counts_as_on_time(self):
        sample = self.orders.head(1).copy()
        sample["received_date"] = sample["promised_date"]
        row = reconcile_sql(sample).iloc[0]
        self.assertEqual(row["on_time_lines"], 1)
        self.assertEqual(row["late_lines"], 0)


if __name__ == "__main__":
    unittest.main()
