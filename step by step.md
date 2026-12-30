# Inventory Planning | Daily Unit Forecasts

## How I would explain it in an interview

Imagine I have to place tomorrow's order for health and beauty products. I'd start by checking how many units sold each day. The source gives me a row per item, so counting orders would miss a second item in the same basket.

In [the script](product_demand_prediction.py) I joined each item to one product and one order. I filled gaps in the calendar to keep Tuesdays lined up with Tuesdays. A zero means no recorded sales. I don't know if the product was available.

I set aside eight weeks. Each morning I could use last week's count for that weekday and the previous seven days of sales. I compared those two simple guesses with a random forest. I added the absolute errors and divided by actual units, which keeps a zero-sales day from breaking the calculation.

For health and beauty, the forest cut the error from 32.47% to 28.29% versus the rolling average. For sports, the difference was only 1.03 percentage points. I'd start a pilot with health and beauty and ask for inventory and lead-time records before turning tomorrow's forecast into a purchase order.

## A closer look at the code

- `validate="many_to_one"`: Checks that each item matches at most one product and one order record during joins.
- `unstack(fill_value=0)`: Converts category groups into daily columns and fills absent category-day combinations.
- `counts.reindex(dates, fill_value=0)`: Creates a continuous calendar. A zero means no recorded sale, not proof of no customer demand.
- `units.shift(7)`: Uses sales from the same weekday one week earlier as a simple baseline feature.
- `units.shift(1).rolling(7).mean()`: Calculates the previous seven days' average without including the current day's sales.
- `x.iloc[-56:]`: Holds out the final 56 days to check future-period performance.
- `abs(actual - predicted).sum() / actual.sum()`: WAPE scales total absolute unit error by total observed units. It is not per-day percentage error.

[Full line-by-line reference for the earlier version](https://github.com/pouyanrezania/Product_Demand_Prediction/blob/893b1d74001d36efcd7bd8e9c6191a22091a85f9/step%20by%20step.md) · [Back to the project](README.md)
