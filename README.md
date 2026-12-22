# Auto Parts Supply Chain: Predicting Late Deliveries

## Project overview

When an auto parts delivery is late, it can disrupt production. A supply chain planner may have hundreds of orders to check and not enough time to look at every one.

This project explores a simple question: if a planner can review only about 20% of new orders each week, can machine learning help identify more of the orders that will arrive late?

The analysis uses Python, SQL and 24,000 simulated purchase-order lines. The data represents 24 fictional suppliers, three plants and six types of auto parts. No real company data was used.

## How the data was prepared

Each order includes the supplier, part family, plant, distance, quantity, priority, order quarter and promised lead time. Only information available when an order is placed is used to make predictions.

An order is late when its actual receipt date is after its promised date. An order with no receipt date is treated as unknown. The analysis measures delivery timing, not whether an order was received in full.

The data is split by date rather than randomly, so the model is tested on a later period.

| Period | Order lines | Late rate | Purpose |
| --- | ---: | ---: | --- |
| 2022 to Nov. 1, 2023 | 11,105 | 27.7% | Training |
| 2024 through Nov. 1 | 5,033 | 27.2% | Validation |
| 2025 | 5,906 | 36.4% | Testing |

A 60-day gap before each new year allows the training and validation delivery outcomes to be known before the next period starts. The generator caps receipt time at 56 days, and the test allows receipts until March 2, 2026. The higher late rate in 2025 is part of the simulation.

## Models and comparison

- **Constant score:** Every order receives the same score, equal to the training late rate.
- **Planner rule:** Orders with short promised lead times relative to their distance are ranked higher. The rule uses 8, 12 and 16 days for local, regional and long-haul orders.
- **Logistic regression:** Estimates the risk of late arrival using the order details.
- **Random forest:** Uses the same features but allows for more complex relationships.

Data transformations are fit only on the training set. Logistic regression performed better on validation average precision (0.646 versus 0.578), so it was selected before testing on 2025. The test results were not used to tune or refit the models.

For each week (Monday to Sunday), the methods rank new orders and select the top 20%, rounded down. Ties are resolved by the lower order ID, which is not a model feature. The same weekly budget applies to all methods, including partial weeks.

## Results

In the test set, 2,151 out of 5,906 order lines eventually arrived late. Each method was allowed to flag 1,162 lines.

| Method | Avg. precision | Late lines found | Review precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Constant score | 0.364 | 408 | 35.1% | 19.0% |
| Planner rule | 0.593 | 766 | 65.9% | 35.6% |
| **Logistic regression** | **0.743** | **908** | **78.1%** | **42.2%** |
| Random forest | 0.684 | 858 | 73.8% | 39.9% |
| Logistic regression without supplier ID | 0.707 | 873 | 75.1% | 40.6% |

![Comparison of late order lines identified with the same review budget](results/late_lines_found.png)

The main takeaway is that logistic regression identified 142 more late lines than the planner rule, without increasing the number of reviews. About 78% of the flagged lines were actually late in the simulation. This does not mean the model prevented those delays.

The results were not equally strong across all parts. Recall was 50.4% for wiring harnesses and 36.0% for sensors. Excluding supplier ID also reduced the number of late lines identified from 908 to 873.

Average precision measures how well the model ranks late orders across thresholds. Review precision measures the share of flagged orders that were late, while recall measures the share of all late orders that were flagged.

## What could be improved

The dataset is synthetic, and the model can learn patterns that were deliberately built into it. It has not been tested on real suppliers or on suppliers unseen during training.

The weekly review list uses information saved when orders were placed. It does not check whether an order has already arrived by review time or whether there is enough time to act. A real application would need to account for open orders, partial deliveries, changed promised dates and actual planner feedback.

## How to run

Tested with Python 3.12. Install the packages, run the seven tests and reproduce the analysis:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python analyze.py
```

To generate a CSV of the fictional orders (seed 42):

```bash
python simulate_orders.py --out data/synthetic_orders.csv
```

### Project files

- [Order simulator](simulate_orders.py)
- [Python analysis](analyze.py)
- [SQL query for monthly on-time delivery](sql/on_time_delivery.sql)
- [Model metrics](results/model_metrics.csv)
- [Dataset splits](results/splits.csv)
- [Monthly supplier results](results/on_time_by_month_supplier.csv)
- [Results by part family](results/test_by_part_family.csv)
- [Tests](test_analysis.py)
- [Requirements](requirements.txt)

The SQL query independently calculates delivery counts by month and supplier. The Python analysis checks these results against pandas, including unknown receipts.

*This is an educational portfolio project developed with AI assistance. All results are based on simulated data, and the project does not send alerts or change any orders.*
