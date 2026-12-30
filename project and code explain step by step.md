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

The table follows the actual file **line by line**, including imports, comments and lines that continue a longer expression. For multiline Python statements, read adjacent rows together. Explanations describe what the code does and why that operation belongs in the analysis.

| Line | Code | What it does and why I used it |
|---:|---|---|
| 1 | `"""Compare demand estimates for three product categories."""` | Module or function description, included to explain the purpose of this code. |
| 2 | ` ` | Blank line separating logical steps for readability. |
| 3 | `from pathlib import Path` | Imports Path from pathlib so this script can use those functions or models. |
| 4 | `import sys` | Imports sys for the data-processing or program operations used below. |
| 5 | `import zipfile` | Imports zipfile for the data-processing or program operations used below. |
| 6 | `import pandas as pd` | Imports pandas as pd for the data-processing or program operations used below. |
| 7 | `from sklearn.ensemble import RandomForestRegressor` | Imports RandomForestRegressor from sklearn.ensemble so this script can use those functions or models. |
| 8 | ` ` | Blank line separating logical steps for readability. |
| 9 | `root = Path(__file__).resolve().parent` | Assigns the expression Path(__file__).resolve().parent to root; this prepares a value used by the next analysis step. |
| 10 | `categories = ["cama_mesa_banho", "beleza_saude", "esporte_lazer"]` | Assigns the expression ["cama_mesa_banho", "beleza_saude", "esporte_lazer"] to categories; this prepares a value used by the next analysis step. |
| 11 | ` ` | Blank line separating logical steps for readability. |
| 12 | ` ` | Blank line separating logical steps for readability. |
| 13 | `def daily_counts(path):` | Starts the daily_counts helper function; its following indented lines implement this step. |
| 14 | `    with zipfile.ZipFile(path) as z:` | Opens a managed context for zipfile.ZipFile(path) as z; Python closes or cleans it up when the block ends. |
| 15 | `        orders = pd.read_csv(` | Reads the specified CSV into orders for analysis. |
| 16 | `            z.open("olist_orders_dataset.csv"),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 17 | `            usecols=["order_id", "order_purchase_timestamp", "order_status"],` | Assigns the expression ["order_id", "order_purchase_timestamp", "order_status"], to usecols; this prepares a value used by the next analysis step. |
| 18 | `        )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 19 | `        items = pd.read_csv(` | Reads the specified CSV into items for analysis. |
| 20 | `            z.open("olist_order_items_dataset.csv"), usecols=["order_id", "product_id"]` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 21 | `        )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 22 | `        products = pd.read_csv(` | Reads the specified CSV into products for analysis. |
| 23 | `            z.open("olist_products_dataset.csv"),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 24 | `            usecols=["product_id", "product_category_name"],` | Assigns the expression ["product_id", "product_category_name"], to usecols; this prepares a value used by the next analysis step. |
| 25 | `        )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 26 | `    data = items.merge(products, validate="many_to_one").merge(` | Checks that each item matches at most one product and one order record during joins. |
| 27 | `        orders, validate="many_to_one"` | Checks that each item matches at most one product and one order record during joins. |
| 28 | `    )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 29 | `    data = data[` | Assigns the expression data[ to data; this prepares a value used by the next analysis step. |
| 30 | `        data.order_status.eq("delivered") & data.product_category_name.isin(categories)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 31 | `    ].copy()` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 32 | `    data["date"] = pd.to_datetime(data.order_purchase_timestamp).dt.normalize()` | Creates or updates column "date" in data using pd.to_datetime(data.order_purchase_timestamp).dt.normalize(). |
| 33 | `    # Include days with no recorded sales.` | Documents the reason for the next operation:  |
| 34 | `    counts = (` | Assigns the expression ( to counts; this prepares a value used by the next analysis step. |
| 35 | `        data.groupby(["date", "product_category_name"]).size().unstack(fill_value=0)` | Converts category groups into daily columns and fills absent category-day combinations. |
| 36 | `    )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 37 | `    dates = pd.date_range("2017-01-01", "2018-08-28", name="date")` | Assigns the expression pd.date_range("2017-01-01", "2018-08-28", name="date") to dates; this prepares a value used by the next analysis step. |
| 38 | `    return counts.reindex(dates, fill_value=0)` | Creates a continuous calendar; a zero means no recorded sale, not proof of no customer demand. |
| 39 | ` ` | Blank line separating logical steps for readability. |
| 40 | ` ` | Blank line separating logical steps for readability. |
| 41 | `if len(sys.argv) &gt; 1:` | Checks len(sys.argv) > 1; the following indented lines run only when the condition is true. |
| 42 | `    data = daily_counts(sys.argv[1])` | Assigns the expression daily_counts(sys.argv[1]) to data; this prepares a value used by the next analysis step. |
| 43 | `    data.to_csv(root / "daily.csv")` | Exports the data results to CSV so they can be reviewed independently of the code. |
| 44 | `else:` | Handles the alternative case when the preceding condition is false. |
| 45 | `    data = pd.read_csv(root / "daily.csv", index_col="date", parse_dates=True)` | Reads the specified CSV into data for analysis. |
| 46 | `assert data.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()` | Checks data.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all() to catch an unexpected data or pipeline condition early. |
| 47 | ` ` | Blank line separating logical steps for readability. |
| 48 | `results = []` | Assigns the expression [] to results; this prepares a value used by the next analysis step. |
| 49 | `for category in categories:` | Loops over categories, assigning each item to category so the same operation runs for every item. |
| 50 | `    units = data[category]` | Assigns the expression data[category] to units; this prepares a value used by the next analysis step. |
| 51 | `    x = pd.DataFrame(` | Creates a structured pandas table called x to organize features or results. |
| 52 | `        {` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 53 | `            "weekday": units.index.weekday,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 54 | `            "last_week": units.shift(7),` | Uses sales from the same weekday one week earlier as a simple baseline feature. |
| 55 | `            "mean7": units.shift(1).rolling(7).mean(),` | Calculates the previous seven days' average without including the current day's sales. |
| 56 | `        }` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 57 | `    ).dropna()` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 58 | `    train = x.iloc[:-56]` | Assigns the expression x.iloc[:-56] to train; this prepares a value used by the next analysis step. |
| 59 | `    test = x.iloc[-56:]` | Holds out the final 56 days to check future-period performance. |
| 60 | `    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42)` | Assigns the expression RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42) to model; this prepares a value used by the next analysis step. |
| 61 | `    model.fit(train, units.loc[train.index])` | Fits model on the specified training inputs and labels; this is the learning step. |
| 62 | `    actual = units.loc[test.index]` | Assigns the expression units.loc[test.index] to actual; this prepares a value used by the next analysis step. |
| 63 | `    predictions = {` | Assigns the expression { to predictions; this prepares a value used by the next analysis step. |
| 64 | `        "forest": model.predict(test),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 65 | `        "same_weekday": test.last_week,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 66 | `        "rolling_mean": test.mean7,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 67 | `    }` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 68 | `    for method, predicted in predictions.items():` | Loops over predictions.items(), assigning each item to method, predicted so the same operation runs for every item. |
| 69 | `        # WAPE measures absolute error relative to the units sold.` | Documents the reason for the next operation:  |
| 70 | `        error = 100 * abs(actual - predicted).sum() / actual.sum()` | WAPE scales total absolute unit error by total observed units; it is not per-day percentage error. |
| 71 | `        results.append([category, method, actual.sum(), round(error, 2)])` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 72 | `report = pd.DataFrame(results, columns=["category", "method", "units", "wape_pct"])` | Creates a structured pandas table called report to organize features or results. |
| 73 | `report.to_csv(root / "comparison.csv", index=False)` | Exports the report results to CSV so they can be reviewed independently of the code. |
| 74 | `print(report.to_string(index=False))` | Prints a check or result so I can inspect what the run produced. |
| 75 | ` ` | Blank line separating logical steps for readability. |


## Interpretation

See [README](README.md) for the results, data sources, and limitations. Code execution alone does not establish generalization or business impact.
