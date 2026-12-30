# Project and Code Explain Step by Step

This document describes the project workflow and explains the source code line by line. For multiline statements, read adjacent lines together.

## Project overview

I combined item, product and order data, counted daily units in three categories, and compared a random forest with simple time-series baselines.

## Main technical decision

I used lagged sales rather than future information. Observed sales are only a proxy for demand because stockouts are not recorded.

## Project workflow

1. Read order, item and product tables from the Olist ZIP and join on product and order keys.
2. Keep three selected product categories and count one unit per item row.
3. Create a daily calendar and fill days without recorded sales with zero recorded units.
4. Build weekday, seven-day lag and previous-seven-day-average predictors.
5. Train one random forest per category and evaluate the last 56 days as one-day-ahead forecasts.
6. Compare WAPE with last-week-same-day and rolling-average baselines; distinguish observed sales from true demand.

## Key code decisions

- `validate="many_to_one"`: Checks that each item matches at most one product and one order record during joins.
- `unstack(fill_value=0)`: Converts category groups into daily columns and fills absent category-day combinations.
- `counts.reindex(dates, fill_value=0)`: Creates a continuous calendar; a zero means no recorded sale, not proof of no customer demand.
- `units.shift(7)`: Uses sales from the same weekday one week earlier as a simple baseline feature.
- `units.shift(1).rolling(7).mean()`: Calculates the previous seven days' average without including the current day's sales.
- `x.iloc[-56:]`: Holds out the final 56 days to check future-period performance.
- `abs(actual - predicted).sum() / actual.sum()`: WAPE scales total absolute unit error by total observed units; it is not per-day percentage error.

## Main source file: `product_demand_prediction.py`

The table follows the source file in order and keeps the original line numbers. Empty lines and closing punctuation are omitted; read multiline expressions together.

| Line | Code | What it does and why I used it |
|---:|---|---|
| 1 | `"""Compare demand estimates for three product categories."""` | States the purpose of this script or function for readers of the source. |
| 3 | `from pathlib import Path` | Makes Path available from pathlib for the operations in this script. |
| 4 | `import sys` | Makes sys available from the installed Python package for the operations in this script. |
| 5 | `import zipfile` | Makes zipfile available from the installed Python package for the operations in this script. |
| 6 | `import pandas as pd` | Makes pandas as pd available from the installed Python package for the operations in this script. |
| 7 | `from sklearn.ensemble import RandomForestRegressor` | Makes RandomForestRegressor available from sklearn.ensemble for the operations in this script. |
| 9 | `root = Path(__file__).resolve().parent` | Stores Path(__file__).resolve().parent in root; this value is used by the following analysis step. |
| 10 | `categories = ["cama_mesa_banho", "beleza_saude", "esporte_lazer"]` | Stores ["cama_mesa_banho", "beleza_saude", "esporte_lazer"] in categories; this value is used by the following analysis step. |
| 13 | `def daily_counts(path):` | Defines daily_counts as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 14 | `    with zipfile.ZipFile(path) as z:` | Uses a context manager for zipfile.ZipFile(path) as z so the file or database resource is released after this block. |
| 15 | `        orders = pd.read_csv(` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 16 | `            z.open("olist_orders_dataset.csv"),` | Supplies z.open("olist_orders_dataset.csv") as an argument or value in the surrounding multiline operation. |
| 17 | `            usecols=["order_id", "order_purchase_timestamp", "order_status"],` | Stores ["order_id", "order_purchase_timestamp", "order_status"], in usecols; this value is used by the following analysis step. |
| 19 | `        items = pd.read_csv(` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 20 | `            z.open("olist_order_items_dataset.csv"), usecols=["order_id", "product_id"]` | Executes or configures z.open("olist_order_items_dataset.csv"), usecols=["order_id", "product_id"] within the current processing step. |
| 22 | `        products = pd.read_csv(` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 23 | `            z.open("olist_products_dataset.csv"),` | Supplies z.open("olist_products_dataset.csv") as an argument or value in the surrounding multiline operation. |
| 24 | `            usecols=["product_id", "product_category_name"],` | Stores ["product_id", "product_category_name"], in usecols; this value is used by the following analysis step. |
| 26 | `    data = items.merge(products, validate="many_to_one").merge(` | Checks that each item matches at most one product and one order. |
| 27 | `        orders, validate="many_to_one"` | Checks that each item matches at most one product and one order. |
| 29 | `    data = data[` | Stores data[ in data; this value is used by the following analysis step. |
| 30 | `        data.order_status.eq("delivered") & data.product_category_name.isin(categories)` | The retrospective delivered-order filter is a limitation because stockouts and incomplete deliveries are unknown. |
| 31 | `    ].copy()` | Executes or configures ].copy() within the current processing step. |
| 32 | `    data["date"] = pd.to_datetime(data.order_purchase_timestamp).dt.normalize()` | Parses dates into a consistent datetime type for cutoff and grouping calculations. |
| 33 | `    # Include days with no recorded sales.` | Include days with no recorded sales. This documents the choice immediately below. |
| 34 | `    counts = (` | Stores ( in counts; this value is used by the following analysis step. |
| 35 | `        data.groupby(["date", "product_category_name"]).size().unstack(fill_value=0)` | Counts item rows as observed daily unit sales per category. |
| 37 | `    dates = pd.date_range("2017-01-01", "2018-08-28", name="date")` | Stores pd.date_range("2017-01-01", "2018-08-28", name="date") in dates; this value is used by the following analysis step. |
| 38 | `    return counts.reindex(dates, fill_value=0)` | Creates a continuous daily calendar for comparable lag features. |
| 41 | `if len(sys.argv) &gt; 1:` | Runs the following block only when len(sys.argv) > 1 is true. |
| 42 | `    data = daily_counts(sys.argv[1])` | Stores daily_counts(sys.argv[1]) in data; this value is used by the following analysis step. |
| 43 | `    data.to_csv(root / "daily.csv")` | Exports the resulting table as CSV so the calculation can be checked independently. |
| 44 | `else:` | Handles the alternative branch of the preceding condition. |
| 45 | `    data = pd.read_csv(root / "daily.csv", index_col="date", parse_dates=True)` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 46 | `assert data.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()` | Fails early if data.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all() is false, preventing an unexpected input from silently reaching the report. |
| 48 | `results = []` | Stores [] in results; this value is used by the following analysis step. |
| 49 | `for category in categories:` | Repeats the following operation for each category taken from categories. |
| 50 | `    units = data[category]` | Stores data[category] in units; this value is used by the following analysis step. |
| 51 | `    x = pd.DataFrame(` | Constructs a table of intermediate features or reported results. |
| 52 | `        {` | Executes or configures { within the current processing step. |
| 53 | `            "weekday": units.index.weekday,` | Specifies "weekday": units.index.weekday as an input field, configuration value, or output label for the surrounding statement. |
| 54 | `            "last_week": units.shift(7),` | Uses units from the same weekday one week earlier. |
| 55 | `            "mean7": units.shift(1).rolling(7).mean(),` | Uses the previous seven days, excluding the day being predicted. |
| 57 | `    ).dropna()` | Removes rows with missing required fields before fitting or evaluation. |
| 58 | `    train = x.iloc[:-56]` | Trains on earlier observations, keeping the final 56 days out of model fitting. |
| 59 | `    test = x.iloc[-56:]` | Evaluates on the most recent 56 days as one-day-ahead forecasts. |
| 60 | `    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42)` | Stores RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42) in model; this value is used by the following analysis step. |
| 61 | `    model.fit(train, units.loc[train.index])` | Fits the model using the explicitly supplied training features and targets. |
| 62 | `    actual = units.loc[test.index]` | Selects the specified rows or columns; for time series, the boundary determines which observations are visible. |
| 63 | `    predictions = {` | Stores { in predictions; this value is used by the following analysis step. |
| 64 | `        "forest": model.predict(test),` | Generates predictions on the supplied feature rows for later error measurement. |
| 65 | `        "same_weekday": test.last_week,` | Specifies "same_weekday": test.last_week as an input field, configuration value, or output label for the surrounding statement. |
| 66 | `        "rolling_mean": test.mean7,` | Specifies "rolling_mean": test.mean7 as an input field, configuration value, or output label for the surrounding statement. |
| 68 | `    for method, predicted in predictions.items():` | Repeats the following operation for each method, predicted taken from predictions.items(). |
| 69 | `        # WAPE measures absolute error relative to the units sold.` | WAPE measures absolute error relative to the units sold. This documents the choice immediately below. |
| 70 | `        error = 100 * abs(actual - predicted).sum() / actual.sum()` | WAPE divides total absolute unit error by total observed units; it is not an average daily percentage. |
| 71 | `        results.append([category, method, actual.sum(), round(error, 2)])` | WAPE divides total absolute unit error by total observed units; it is not an average daily percentage. |
| 72 | `report = pd.DataFrame(results, columns=["category", "method", "units", "wape_pct"])` | Constructs a table of intermediate features or reported results. |
| 73 | `report.to_csv(root / "comparison.csv", index=False)` | Exports the resulting table as CSV so the calculation can be checked independently. |
| 74 | `print(report.to_string(index=False))` | Executes or configures print(report.to_string(index=False)) within the current processing step. |


## Interpretation

See [README](README.md) for the results, data sources, and limitations. Code execution alone does not establish generalization or business impact.
