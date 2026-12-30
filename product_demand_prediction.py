"""Compare demand estimates for three product categories."""

from pathlib import Path
import sys
import zipfile
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

root = Path(__file__).resolve().parent
categories = ["cama_mesa_banho", "beleza_saude", "esporte_lazer"]


def daily_counts(path):
    with zipfile.ZipFile(path) as z:
        orders = pd.read_csv(
            z.open("olist_orders_dataset.csv"),
            usecols=["order_id", "order_purchase_timestamp", "order_status"],
        )
        items = pd.read_csv(
            z.open("olist_order_items_dataset.csv"), usecols=["order_id", "product_id"]
        )
        products = pd.read_csv(
            z.open("olist_products_dataset.csv"),
            usecols=["product_id", "product_category_name"],
        )
    data = items.merge(products, on="product_id", validate="many_to_one")
    data = data.merge(orders, on="order_id", validate="many_to_one")
    data = data[
        data.order_status.eq("delivered") & data.product_category_name.isin(categories)
    ].copy()
    data["date"] = pd.to_datetime(data.order_purchase_timestamp).dt.normalize()
    # Include days with no recorded sales.
    counts = (
        data.groupby(["date", "product_category_name"]).size().unstack(fill_value=0)
    )
    dates = pd.date_range("2017-01-01", "2018-08-28", name="date")
    return counts.reindex(dates, fill_value=0)


if len(sys.argv) > 1:
    data = daily_counts(sys.argv[1])
    data.to_csv(root / "daily.csv")
else:
    data = pd.read_csv(root / "daily.csv", index_col="date", parse_dates=True)
assert data.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()

results = []
for category in categories:
    units = data[category]
    x = pd.DataFrame(
        {
            "weekday": units.index.weekday,
            "last_week": units.shift(7),
            "mean7": units.shift(1).rolling(7).mean(),
        }
    ).dropna()
    # Leave eight weeks for daily checks.
    train = x.iloc[:-56]
    test = x.iloc[-56:]
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42)
    model.fit(train, units.loc[train.index])
    actual = units.loc[test.index]
    predictions = {
        "forest": model.predict(test),
        "same_weekday": test.last_week,
        "rolling_mean": test.mean7,
    }
    for method, predicted in predictions.items():
        # WAPE measures absolute error relative to the units sold.
        error = 100 * abs(actual - predicted).sum() / actual.sum()
        results.append([category, method, actual.sum(), round(error, 2)])
report = pd.DataFrame(results, columns=["category", "method", "units", "wape_pct"])
report.to_csv(root / "comparison.csv", index=False)
print(report.to_string(index=False))
