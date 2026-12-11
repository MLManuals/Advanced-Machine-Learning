"""Chapter 14: Forecasting in Practice -- the code from the book, run top to bottom."""


# Moving Averages and Smoothing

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

from sklearn.metrics import mean_absolute_error

shop = bakery.copy()
shop["yesterday"] = shop["sales"].shift(1)
shop["last_week"] = shop["sales"].shift(7)
future = shop["date"].dt.year == 2024

for name in ["yesterday", "last_week"]:
    error = mean_absolute_error(shop["sales"][future], shop[name][future])
    print(name, round(error, 1))

shop["avg_7"] = shop["sales"].shift(1).rolling(7).mean()
shop["avg_28"] = shop["sales"].shift(1).rolling(28).mean()
for name in ["avg_7", "avg_28"]:
    error = mean_absolute_error(shop["sales"][future], shop[name][future])
    print(name, round(error, 1))


# Lag and Rolling Window Features

shop["promo_last_week"] = shop["promo"].shift(7)
shop["dow"] = shop["date"].dt.dayofweek
shop["month"] = shop["date"].dt.month
ready = shop.dropna().reset_index(drop=True)
preview = ready[["date", "sales", "last_week", "avg_7", "promo", "promo_last_week"]]
print(preview.head(2).to_string(index=False))


# Forecasting With Gradient Boosting

from lightgbm import LGBMRegressor

features = ["yesterday", "last_week", "avg_7", "avg_28",
            "dow", "month", "promo", "promo_last_week"]
train = ready[ready["date"].dt.year < 2024]
test = ready[ready["date"].dt.year == 2024]

change = train["sales"] - train["last_week"]
booster = LGBMRegressor(n_estimators=400, learning_rate=0.03,
                        num_leaves=31, verbose=-1)
booster.fit(train[features], change)
boost_forecast = booster.predict(test[features]) + test["last_week"]
print(round(mean_absolute_error(test["sales"], boost_forecast), 1))

importance = sorted(zip(features, booster.feature_importances_),
                    key=lambda pair: -pair[1])
for name, value in importance:
    print(name, int(value))


# Combining Different Forecasts

from sklearn.linear_model import LinearRegression

def columns(frame):
    dummies = pd.get_dummies(frame[["dow", "month"]], columns=["dow", "month"])
    numbers = frame[["yesterday", "last_week", "avg_7", "avg_28",
                      "promo", "promo_last_week"]]
    return pd.concat([numbers, dummies], axis=1).astype(float)

grid = columns(train)
line = LinearRegression().fit(grid, change)
test_grid = columns(test).reindex(columns=grid.columns, fill_value=0)
line_forecast = line.predict(test_grid) + test["last_week"]
print(round(mean_absolute_error(test["sales"], line_forecast), 1))

combined = (boost_forecast + line_forecast) / 2
print("boosting", round(mean_absolute_error(test["sales"], boost_forecast), 1))
print("linear", round(mean_absolute_error(test["sales"], line_forecast), 1))
print("combined", round(mean_absolute_error(test["sales"], combined), 1))


# Practice and Review

level = LGBMRegressor(n_estimators=400, learning_rate=0.03,
                      num_leaves=31, verbose=-1)
level.fit(train[features], train["sales"])
level_forecast = level.predict(test[features])
print(round(mean_absolute_error(test["sales"], level_forecast), 1))
print(train["sales"].max(), test["sales"].max())

for w in [0.5, 0.6, 0.7, 0.8]:
    blend = w * boost_forecast + (1 - w) * line_forecast
    print(w, round(mean_absolute_error(test["sales"], blend), 2))

shop["lag_14"] = shop["sales"].shift(14)
ready14 = shop.dropna().reset_index(drop=True)
features14 = features + ["lag_14"]
train14 = ready14[ready14["date"].dt.year < 2024]
test14 = ready14[ready14["date"].dt.year == 2024]
booster14 = LGBMRegressor(n_estimators=400, learning_rate=0.03,
                          num_leaves=31, verbose=-1)
booster14.fit(train14[features14], train14["sales"] - train14["last_week"])
forecast14 = booster14.predict(test14[features14]) + test14["last_week"]
print(round(mean_absolute_error(test14["sales"], forecast14), 1))
ranked = sorted(zip(features14, booster14.feature_importances_),
                key=lambda pair: -pair[1])
print([name for name, value in ranked][:3])
