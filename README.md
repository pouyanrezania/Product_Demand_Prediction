# Product Demand Forecasting | Inventory Planning

**[Interview walkthrough + line-by-line explanation of the main Python script](INTERVIEW_CODE_WALKTHROUGH.md)**

How many units might a store need tomorrow? I compared three methods using daily sales from three Olist categories. I used units sold as a rough measure of demand, since I don't know when items were out of stock.

![Health and beauty had the lowest forecast error](results.svg)

| Category | Random forest | Previous week, same day | Seven-day mean |
|---|---:|---:|---:|
| Bed, bath and table | 33.25% | 51.74% | 35.06% |
| Health and beauty | 28.29% | 43.91% | 32.47% |
| Sports and leisure | 32.20% | 43.45% | 33.23% |

Each percentage is the sum of absolute errors divided by units sold (WAPE). Lower is better. In sports the forest improved on a simple average by just 1.03 percentage points. I'd consider whether that difference justifies maintaining a model.

## How I tested it

1. I joined order items to products and orders. Each item row contributes one unit. I filled calendar gaps with zero recorded units to keep weekly comparisons aligned.
2. I kept the last 56 days for testing. For each day I used its weekday, sales seven days earlier and the mean of the previous seven days.
3. I fitted one forest per category. During testing, yesterday's observed sales could inform today's estimate. This tests a one-day horizon, not a single 56-day forecast.
4. I saved [the errors and unit counts](comparison.csv). For an inventory decision I'd next separate underestimates from overestimates because a stockout and leftover goods have different costs.

## Run

~~~bash
python3 -m pip install -r requirements.txt
python3 product_demand_prediction.py
~~~

[Code](product_demand_prediction.py) · [Daily counts](daily.csv). To recreate daily.csv, pass the original Olist zip as an argument. I selected purchases from January 1, 2017 through August 28, 2018 that were eventually delivered. This hindsight filter and incomplete deliveries near the end can bias results.

## Source

I adapted the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) by filtering and aggregating the original tables. This educational project and its derived data are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

[More projects by Pouyan Rezania](https://github.com/pouyanrezania)
