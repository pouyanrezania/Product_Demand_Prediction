# Interview walkthrough and line-by-line code guide

This guide explains the **current code in [product_demand_prediction.py](product_demand_prediction.py)**. It is written in first person so I can practice explaining my decisions in a job interview. The code comments and line references describe the repository version reviewed for this guide; they are not a claim that every experiment was done in this exact order.

## How I would explain the project in an interview

**Question: What problem were you trying to solve?**

I combined item, product and order data, counted daily units in three categories, and compared a random forest with simple time-series baselines.

**Question: What was the most important design decision?**

I used lagged sales rather than future information. Observed sales are only a proxy for demand because stockouts are not recorded.

**Question: How did you work through it, step by step?**

1. I identified the business question and checked which dataset fields could answer it.
2. I read and prepared the records, paying attention to missing values, dates, joins and possible leakage.
3. I created features or SQL summaries using the code linked below.
4. I chose a simple comparison or baseline before interpreting the more complex method.
5. I evaluated results with the metric that matches the business question.
6. I checked limitations and saved results so another person could review them.

**Question: What would you improve next?**

I would test the approach on newer and more varied data, add checks for unusual inputs, and compare the practical cost of mistakes before recommending operational use.

## Code walkthrough: `product_demand_prediction.py`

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
| 26 | `    data = items.merge(products, validate="many_to_one").merge(` | Joins related records and saves them in data; join keys and cardinality matter to avoid duplicated counts. |
| 27 | `        orders, validate="many_to_one"` | This line contributes orders, validate="many_to_one" to the surrounding operation; I would explain it together with the preceding and following lines. |
| 28 | `    )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 29 | `    data = data[` | Assigns the expression data[ to data; this prepares a value used by the next analysis step. |
| 30 | `        data.order_status.eq("delivered") & data.product_category_name.isin(categories)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 31 | `    ].copy()` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 32 | `    data["date"] = pd.to_datetime(data.order_purchase_timestamp).dt.normalize()` | Creates or updates column "date" in data using pd.to_datetime(data.order_purchase_timestamp).dt.normalize(). |
| 33 | `    # Include days with no recorded sales.` | Documents the reason for the next operation:  |
| 34 | `    counts = (` | Assigns the expression ( to counts; this prepares a value used by the next analysis step. |
| 35 | `        data.groupby(["date", "product_category_name"]).size().unstack(fill_value=0)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 36 | `    )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 37 | `    dates = pd.date_range("2017-01-01", "2018-08-28", name="date")` | Assigns the expression pd.date_range("2017-01-01", "2018-08-28", name="date") to dates; this prepares a value used by the next analysis step. |
| 38 | `    return counts.reindex(dates, fill_value=0)` | Returns counts.reindex(dates, fill_value=0) to the caller as the result of this helper. |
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
| 54 | `            "last_week": units.shift(7),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 55 | `            "mean7": units.shift(1).rolling(7).mean(),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 56 | `        }` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 57 | `    ).dropna()` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 58 | `    train = x.iloc[:-56]` | Assigns the expression x.iloc[:-56] to train; this prepares a value used by the next analysis step. |
| 59 | `    test = x.iloc[-56:]` | Assigns the expression x.iloc[-56:] to test; this prepares a value used by the next analysis step. |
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
| 70 | `        error = 100 * abs(actual - predicted).sum() / actual.sum()` | Assigns the expression 100 * abs(actual - predicted).sum() / actual.sum() to error; this prepares a value used by the next analysis step. |
| 71 | `        results.append([category, method, actual.sum(), round(error, 2)])` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 72 | `report = pd.DataFrame(results, columns=["category", "method", "units", "wape_pct"])` | Creates a structured pandas table called report to organize features or results. |
| 73 | `report.to_csv(root / "comparison.csv", index=False)` | Exports the report results to CSV so they can be reviewed independently of the code. |
| 74 | `print(report.to_string(index=False))` | Prints a check or result so I can inspect what the run produced. |
| 75 | ` ` | Blank line separating logical steps for readability. |

## Files to open during an interview

- [Main script](product_demand_prediction.py) — point to the exact operation while explaining it.
- [README](README.md) — discuss the measured outcomes and limitations.

**Important:** This guide documents the current main Python script. Other scripts, SQL, notebooks and dashboards in this repository may have additional implementation details; they are not covered line by line here.
