"""Chapter 13: Time Series Data and Honest Validation -- the code from the book, run top to bottom."""


# What Makes Time Series Data Different

import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
days = pd.date_range("2021-01-01", "2024-12-31", freq="D")
n = len(days)

trend = 200 + np.cumsum(rng.normal(0.06, 1.1, n))
weekday = days.dayofweek.to_numpy()
summer = np.clip(np.sin(2 * np.pi * (days.dayofyear.to_numpy() - 80) / 365), 0, None)
is_weekend = (weekday >= 5).astype(float)
weekend = (35 + 95 * summer) * is_weekend + np.where(weekday == 4, 25, 0)
season = 30 * np.sin(2 * np.pi * (days.dayofyear.to_numpy() - 80) / 365)
promo = rng.choice([0, 1], n, p=[0.85, 0.15])
promo_lift = (18 + 95 * is_weekend) * promo
noise = rng.normal(0, 12, n)

total = trend + weekend + season + promo_lift + noise
bakery = pd.DataFrame({"date": days, "promo": promo,
                       "sales": total.round().clip(min=0).astype(int)})
print(bakery.head(3).to_string(index=False))


# Trend, Seasonality and Noise

labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
by_day = bakery.groupby(bakery["date"].dt.dayofweek)["sales"].mean().round()
by_day.index = labels
print(by_day.to_string())

by_year = bakery.groupby(bakery["date"].dt.year)["sales"].mean().round()
by_year = by_year.rename_axis("year")
print(by_year.to_string())


# Why Shuffling Breaks Time Series

data = bakery.copy()
data["dow"] = data["date"].dt.dayofweek
data["month"] = data["date"].dt.month
data["day_of_year"] = data["date"].dt.dayofyear
data["day_number"] = np.arange(len(data))
features = ["dow", "month", "day_of_year", "day_number", "promo"]

from sklearn.model_selection import KFold, cross_val_score
from lightgbm import LGBMRegressor

def make_model():
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1)

shuffled = KFold(5, shuffle=True, random_state=0)
scores = -cross_val_score(make_model(), data[features], data["sales"],
                          cv=shuffled, scoring="neg_mean_absolute_error")
print([round(float(s), 1) for s in scores])
print(round(scores.mean(), 1))

from sklearn.metrics import mean_absolute_error

train = data[data["date"].dt.year < 2024]
test = data[data["date"].dt.year == 2024]
model = make_model().fit(train[features], train["sales"])
guess = model.predict(test[features])
print(round(mean_absolute_error(test["sales"], guess), 1))

grouped = test.assign(predicted=guess).groupby(test["date"].dt.month)
by_month = grouped[["sales", "predicted"]].mean().round().rename_axis("month")
print(by_month.to_string())


# Walk-Forward Validation

from sklearn.model_selection import TimeSeriesSplit

forward = TimeSeriesSplit(5)
scores = -cross_val_score(make_model(), data[features], data["sales"],
                          cv=forward, scoring="neg_mean_absolute_error")
print([round(float(s), 1) for s in scores])
print(round(scores.mean(), 1))

for i, (train_rows, test_rows) in enumerate(forward.split(data), start=1):
    first = data["date"].iloc[test_rows[0]].date()
    last = data["date"].iloc[test_rows[-1]].date()
    print(i, len(train_rows), len(test_rows), first, last)


# Practice and Review

no_day = ["dow", "month", "day_of_year", "promo"]
plain = make_model().fit(train[no_day], train["sales"])
print(round(mean_absolute_error(test["sales"], plain.predict(test[no_day])), 1))
s = -cross_val_score(make_model(), data[no_day], data["sales"],
                     cv=shuffled, scoring="neg_mean_absolute_error")
print(round(s.mean(), 1))

january = test[test["date"].dt.month == 1]
jan_guess = model.predict(january[features])
print(round(mean_absolute_error(january["sales"], jan_guess), 1))
error = (test["sales"] - guess).abs()
print(error.groupby(test["date"].dt.month).mean().round(1).tolist())

forward10 = TimeSeriesSplit(10)
s10 = -cross_val_score(make_model(), data[features], data["sales"],
                       cv=forward10, scoring="neg_mean_absolute_error")
sizes = [len(tr) for tr, te in forward10.split(data)]
print(sizes)
print([round(float(x), 1) for x in s10], round(s10.mean(), 1))
