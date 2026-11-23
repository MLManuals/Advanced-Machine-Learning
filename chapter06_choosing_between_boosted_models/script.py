"""Chapter 6: Choosing Between Boosted Models -- code from the book, run top to bottom."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# A Fair Way to Compare Models
rng = np.random.default_rng(42)
n = 1000
laptops = pd.DataFrame({
    "age": rng.integers(0, 7, n), "ram": rng.choice([4, 8, 16, 32], n),
    "storage": rng.choice([128, 256, 512, 1024], n),
    "screen": rng.choice([13, 14, 15, 16], n),
    "tier": rng.integers(1, 4, n), "battery": rng.integers(60, 101, n)})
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
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, random_state=seed)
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
print(round(gap.mean(), 2), (gap < 0).sum())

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
