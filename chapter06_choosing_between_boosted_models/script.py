"""Chapter 6: Choosing Between Boosted Models -- the code from the book, run top to bottom."""


# A Fair Way to Compare Models

# %pip install catboost  # run this line in a notebook

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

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

X = laptops.drop(columns="price")
y = laptops["price"]
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

def champions():
    return {
        "XGBoost": XGBRegressor(n_estimators=800, learning_rate=0.1, max_depth=2,
                                min_child_weight=20, reg_lambda=0.1, subsample=0.7,
                                colsample_bytree=0.7, random_state=0),
        "LightGBM": LGBMRegressor(n_estimators=300, learning_rate=0.1, num_leaves=3,
                                  random_state=0, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=300, learning_rate=0.1, depth=3,
                                      random_seed=0, verbose=0)}

for seed in range(10):
    scores = {}
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25,
                                              random_state=seed)
    for name, model in champions().items():
        model.fit(X_tr, y_tr)
        scores[name] = mean_absolute_error(y_va, model.predict(X_va))
    best = min(scores, key=scores.get)
    print(seed, " ".join(f"{v:.1f}" for v in scores.values()), best)

from sklearn.model_selection import RepeatedKFold, cross_validate

folds = RepeatedKFold(n_splits=5, n_repeats=4, random_state=0)
results = {}
for name, model in champions().items():
    scored = cross_validate(model, X, y, cv=folds,
                            scoring="neg_mean_absolute_error")
    results[name] = -scored["test_score"]
    print(name, round(results[name].mean(), 1), round(results[name].std(), 1))

gap = results["CatBoost"] - results["XGBoost"]
print(round(gap.mean(), 2), (gap < 0).sum())  # -0.69 16


# Benchmarking Accuracy and Training Time

from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

contenders = champions()
contenders["Random forest"] = RandomForestRegressor(random_state=0)
contenders["Always the average"] = DummyRegressor()
for name in ["Random forest", "Always the average"]:
    scored = cross_validate(contenders[name], X, y, cv=folds,
                            scoring="neg_mean_absolute_error")
    error = -scored["test_score"]
    print(name, round(error.mean(), 1), round(error.std(), 1))

import time

many = X.sample(100_000, replace=True, random_state=0)
for name, model in contenders.items():
    start = time.perf_counter()
    model.fit(X, y)
    trained = time.perf_counter()
    model.predict(many)
    done = time.perf_counter()
    print(name, round((trained - start) * 1000), round((done - trained) * 1000))


# Comparing Feature Importance

fitted = {name: model.fit(X_train, y_train)
          for name, model in champions().items()}
raw = pd.DataFrame({"XGBoost": fitted["XGBoost"].feature_importances_,
                    "LightGBM": fitted["LightGBM"].feature_importances_,
                    "CatBoost": fitted["CatBoost"].get_feature_importance()},
                   index=X.columns)
print((raw / raw.sum() * 100).round(1))

from sklearn.inspection import permutation_importance

shuffled = pd.DataFrame(
    {name: permutation_importance(model, X_val, y_val, n_repeats=10,
                                  random_state=0,
                                  scoring="neg_mean_absolute_error").importances_mean
     for name, model in fitted.items()}, index=X.columns)
print(shuffled.round(0))


# Practice and Review

folds10 = RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)
results10 = {}
for name, model in champions().items():
    scored = cross_validate(model, X, y, cv=folds10,
                            scoring="neg_mean_absolute_error")
    results10[name] = -scored["test_score"]
    print(name, round(results10[name].mean(), 1),
          round(results10[name].std(), 1))
gap10 = results10["CatBoost"] - results10["XGBoost"]
print(round(gap10.mean(), 2), (gap10 < 0).sum())

for seed, (name, model) in enumerate(champions().items(), start=1):
    own = RepeatedKFold(n_splits=5, n_repeats=4, random_state=seed)
    scored = cross_validate(model, X, y, cv=own,
                            scoring="neg_mean_absolute_error")
    print(name, round(-scored["test_score"].mean(), 1))

X2 = X.copy()
X2["age_again"] = X2["age"]
X2_train, X2_val, y2_train, y2_val = train_test_split(
    X2, y, test_size=0.25, random_state=0)
for name, model in champions().items():
    model.fit(X2_train, y2_train)
    result = permutation_importance(model, X2_val, y2_val, n_repeats=10,
                                    random_state=0,
                                    scoring="neg_mean_absolute_error")
    found = pd.Series(result.importances_mean, index=X2.columns).round()
    print(name, found["age"], found["age_again"])
