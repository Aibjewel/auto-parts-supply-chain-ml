# Auto Parts Supply Chain: Predicting Late Deliveries

A Python and SQL portfolio case study using **24,000 fictional automotive purchase-order lines**. No company or supplier records were used. The goal is to rank new orders for a planner who has time to review about one in five.

**On the simulated 2025 test set, logistic regression put 908 eventually late lines in the review queue. A simple lane-based rule found 766 with the same 1,162 reviews.** That's 142 more late lines identified, not 142 delays prevented.

![The selected logistic regression found 908 eventually late lines, versus 858 for random forest, 766 for the planner rule and 408 for constant scores, at the same 1,162 reviews.](results/late_lines_found.png)

## What the planner sees

Each line has a supplier, part family, destination plant, distance band, quantity, priority, and promised lead time when it is placed. The model uses only those fields and the order quarter to score new lines. A line is **late** if its receipt date in the simulation is after the promised date; an arrival on the promised date is on time. This does not measure partial shipments or on-time-in-full delivery. Missing receipts are unknown, not on time.

The queue groups lines by Monday–Sunday order week, ranks by score, and flags the top 20%, rounded down separately within each week. Ties go to the lower order ID; order ID never enters a model. The test includes partial first and last weeks and applies the same rule to the lines present. This is a retrospective review budget using frozen order-time snapshots. It does not remove lines already received by the time a planner opens the queue, and it assumes no specific follow-up or lead time to intervene.

## How the comparison works

- **Constant score:** Every line gets the training late rate, so the ID tie-break determines which are reviewed. Its average precision equals the late rate in the evaluation set.
- **Planner rule:** Use fixed lane lead-time estimates of 8, 12, and 16 days for local, regional, and long-haul lanes. A promise shorter than the estimate ranks higher.
- **Models:** Logistic regression and a random forest use the same feature list. Transformations are fit on training data only. Validation average precision selected logistic regression (0.646 vs. 0.578); the 2025 test was not used for selection or refitting.

| Period | Lines | Late rate | Use |
| --- | ---: | ---: | --- |
| 2022–23 through Nov. 1, 2023 | 11,105 | 27.7% | Fit models |
| 2024 through Nov. 1 | 5,033 | 27.2% | Choose model |
| 2025 | 5,906 | 36.4% | Held-out evaluation |

Before each January boundary, 60 days of newly placed lines are left out of training or validation. Receipts in this generator are capped at 56 days after placement, so labels from each preceding period can be known before the next begins. The test waits until March 2, 2026 for its receipts. The 2025 rise in lateness is built into the simulator; it is not an observed industry trend.

## Held-out results

All methods review 1,162 of 5,906 lines, or 19.7% after weekly rounding. There were 2,151 eventual late lines.

| Ranking | Avg. precision | Late lines found | Review precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Constant score | 0.364 | 408 | 35.1% | 19.0% |
| Planner rule | 0.593 | 766 | 65.9% | 35.6% |
| **Logistic regression** | **0.743** | **908** | **78.1%** | **42.2%** |
| Random forest | 0.684 | 858 | 73.8% | 39.9% |
| Logistic regression without supplier ID | 0.707 | 873 | 75.1% | 40.6% |

Average precision evaluates the ranking across thresholds. Review precision is the share of flagged lines that were late; recall is the share of all late lines the queue found. Recall varied by part family, from 50.4% for wiring harnesses (227/450) to 36.0% for sensors (103/286). A higher overall score does not make every part family's queue equally useful.

Removing supplier ID cost 35 detections. This checks reliance on known supplier identifiers, **not** performance on new suppliers. The next validation should hold out entire suppliers, compare against an actual planner queue, check whether the flags arrive early enough to act, and account for still-open orders, partial receipts, and changes to promised dates.

## Run it

Tested with Python 3.12 and the packages in [requirements.txt](requirements.txt). No data download or credentials are required.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python analyze.py
```

For an optional copy of the generated lines: `python simulate_orders.py --out data/synthetic_orders.csv`. The simulator uses seed 42, 24 fictional suppliers, three plants, six part families, and three lane lengths. It generates promise lengths from order attributes, then simulates receipts with separate supplier effects, variability, and added disruption in 2025. That setup favors models that pick up these built-in relationships. See the [generator](simulate_orders.py) for the exact assumptions.

- [Model metrics](results/model_metrics.csv), [date splits](results/splits.csv), and [part-family results](results/test_by_part_family.csv).
- [Monthly supplier summary](results/on_time_by_month_supplier.csv): the [SQLite query](sql/on_time_delivery.sql) independently recomputes on-time and late counts from dates. The Python run reconciles every group to pandas, including its missing-receipt count.
- [Test suite](test_analysis.py): includes a two-week example that catches an incorrect global sort and inconsistent tie-breaking.

This educational example was developed with AI assistance. The results describe the simulation, not the performance of a real manufacturer, and the code does not send alerts or alter orders.
