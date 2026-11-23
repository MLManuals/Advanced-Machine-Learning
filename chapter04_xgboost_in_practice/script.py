"""Chapter 4: XGBoost in Practice -- code from the book, run top to bottom."""

import pandas as pd

# --- setup copied from an earlier chapter so this file runs on its own ---
import numpy as np
rng = np.random.default_rng(42)
n = 1000
laptops = pd.DataFrame({
    "age": rng.integers(0, 7, n),
    "ram": rng.choice([4, 8, 16, 32], n),
    "storage": rng.choice([128, 256, 512, 1024], n),
    "screen": rng.choice([13, 14, 15, 16], n),
    "tier": rng.integers(1, 4, n),
    "battery": rng.integers(60, 101, n)})

new_price = (300 * laptops["tier"] + 15 * laptops["ram"]
             + 0.4 * laptops["storage"] + 40 * (laptops["screen"] - 13))
value = new_price * 0.82 ** laptops["age"] * (0.5 + laptops["battery"] / 200)
laptops["price"] = (value + rng.normal(0, 40, n)).round().clip(lower=30)
print(laptops.head(3))

from sklearn.model_selection import train_test_split

X = laptops.drop(columns="price")
y = laptops["price"]
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=0)

# --- this chapter ---

# Training Your First XGBoost Model
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

model = XGBRegressor(n_estimators=300, learning_rate=0.1,
                     max_depth=3, random_state=0)
model.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, model.predict(X_val))))

deep = XGBRegressor(n_estimators=300, learning_rate=0.1,
                    max_depth=8, random_state=0)
deep.fit(X_train, y_train)
print(round(mean_absolute_error(y_train, deep.predict(X_train))),
      round(mean_absolute_error(y_val, deep.predict(X_val))))

guards = [{"reg_lambda": 50},
          {"min_child_weight": 20},
          {"colsample_bytree": 0.7},
          {"reg_lambda": 50, "min_child_weight": 20,
           "subsample": 0.7, "colsample_bytree": 0.7}]

for setting in guards:
    m = XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=8,
                     random_state=0, **setting)
    m.fit(X_train, y_train)
    print(round(mean_absolute_error(y_train, m.predict(X_train))),
          round(mean_absolute_error(y_val, m.predict(X_val))))

watched = XGBRegressor(n_estimators=3000, learning_rate=0.1, max_depth=3,
                       random_state=0, early_stopping_rounds=50)
watched.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
print(watched.best_iteration,
      round(mean_absolute_error(y_val, watched.predict(X_val))))

grid = {"max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "n_estimators": [200, 400, 800],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 5, 10, 20],
        "reg_lambda": [0.1, 1, 10, 50]}

from sklearn.model_selection import RandomizedSearchCV

search = RandomizedSearchCV(XGBRegressor(random_state=0), grid, n_iter=60,
                            cv=5, scoring="neg_mean_absolute_error",
                            random_state=0, n_jobs=-1)
search.fit(X_train, y_train)
print(round(-search.best_score_, 1))
for name in sorted(search.best_params_):
    print(name, search.best_params_[name])

best = search.best_estimator_
print(round(mean_absolute_error(y_val, best.predict(X_val))))
