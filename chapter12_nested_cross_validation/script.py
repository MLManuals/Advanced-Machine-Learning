"""Chapter 12: Nested Cross-Validation -- the code from the book, run top to bottom."""


# Why One Test Set Is Not Enough

import numpy as np
import pandas as pd

rng = np.random.default_rng(5)
n = 1000
homes = pd.DataFrame({
    "area": rng.integers(40, 241, n),
    "people": rng.integers(1, 7, n),
    "thermostat": rng.integers(17, 25, n),
    "insulation": rng.integers(1, 6, n),
    "heat_pump": rng.choice([0, 1], n, p=[0.6, 0.4]),
    "solar": rng.choice([0, 1], n, p=[0.8, 0.2]),
    "appliances": rng.integers(3, 16, n)})
pump_works = (homes["heat_pump"] == 1) & (homes["insulation"] >= 4)
saving = np.where(pump_works, 0.3 * homes["area"], 0)
homes["bill"] = (40 + 1.2 * homes["area"] + 14 * homes["people"]
                 + 9 * (homes["thermostat"] - 17) - 12 * homes["insulation"]
                 + 5 * homes["appliances"] - 45 * homes["solar"] - saving
                 + rng.normal(0, 10, n)).round()

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor

X = homes.drop(columns="bill")
y = homes["bill"]

def make_boost():
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1)

scores = []
for seed in range(50):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                              random_state=seed)
    model = make_boost().fit(X_tr, y_tr)
    scores.append(mean_absolute_error(y_te, model.predict(X_te)))

scores = np.array(scores)
print(round(scores.min(), 1), round(scores.max(), 1),
      round(scores.mean(), 1), round(scores.std(), 2))


# The Problem With Tuning on the Test Set

small = homes.sample(100, random_state=0)
X_small = small.drop(columns="bill")
coin = pd.Series(np.random.default_rng(1).permutation([0] * 50 + [1] * 50),
                 index=small.index)
print(coin.head(8).tolist())

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from lightgbm import LGBMClassifier

space = {"n_estimators": [50, 100, 200, 400],
         "learning_rate": [0.01, 0.03, 0.1, 0.3],
         "num_leaves": [3, 7, 15, 31],
         "min_child_samples": [2, 5, 10, 20, 40],
         "subsample": [0.5, 0.7, 1.0],
         "colsample_bytree": [0.3, 0.5, 0.7, 1.0]}
inner = StratifiedKFold(5, shuffle=True, random_state=0)
search = RandomizedSearchCV(LGBMClassifier(subsample_freq=1, verbose=-1),
                            space, n_iter=50, cv=inner, scoring="accuracy",
                            random_state=0)
search.fit(X_small, coin)
print(round(search.best_score_, 2))

tried = search.cv_results_["mean_test_score"]
print((tried > 0.5).sum(), "of", len(tried), "settings beat a coin")
print(round(tried.min(), 2), round(np.median(tried), 2), round(tried.max(), 2))


# Building Nested Cross-Validation

from sklearn.model_selection import cross_val_score

outer = StratifiedKFold(5, shuffle=True, random_state=1)
nested = cross_val_score(search, X_small, coin, cv=outer, scoring="accuracy")
print(nested.round(2), round(nested.mean(), 2))

from sklearn.model_selection import GridSearchCV, KFold, cross_validate

grid = {"num_leaves": [3, 7, 15], "learning_rate": [0.03, 0.1],
        "n_estimators": [200, 400, 800]}
inner = KFold(5, shuffle=True, random_state=0)
outer = KFold(5, shuffle=True, random_state=1)
tuned = GridSearchCV(LGBMRegressor(verbose=-1), grid, cv=inner,
                     scoring="neg_mean_absolute_error")

result = cross_validate(tuned, X, y, cv=outer,
                        scoring="neg_mean_absolute_error",
                        return_estimator=True)
nested_boost = -result["test_score"]
print(nested_boost.round(2), round(nested_boost.mean(), 2))
for fitted in result["estimator"]:
    print(fitted.best_params_)

tuned.fit(X, y)
print(tuned.best_params_)
print(round(-tuned.best_score_, 2))


# Comparing Models Fairly

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import StackingRegressor

stack = StackingRegressor([("linear", LinearRegression()),
                           ("boost", make_boost())],
                          final_estimator=LinearRegression(), cv=5)
for name, model in [("linear", LinearRegression()), ("stack", stack)]:
    s = -cross_val_score(model, X, y, cv=outer,
                         scoring="neg_mean_absolute_error")
    print(name, s.round(2), round(s.mean(), 2))

import lightgbm as lgb

def early_stopped(X_fit, y_fit):
    X_a, X_watch, y_a, y_watch = train_test_split(X_fit, y_fit,
                                                  test_size=0.2,
                                                  random_state=0)
    model = LGBMRegressor(n_estimators=3000, learning_rate=0.05,
                          verbose=-1)
    model.fit(X_a, y_a, eval_set=[(X_watch, y_watch)],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model, X_watch, y_watch

flattering, honest = [], []
for train_rows, test_rows in outer.split(X):
    model, X_watch, y_watch = early_stopped(X.iloc[train_rows],
                                            y.iloc[train_rows])
    flattering.append(mean_absolute_error(y_watch, model.predict(X_watch)))
    sealed = model.predict(X.iloc[test_rows])
    honest.append(mean_absolute_error(y.iloc[test_rows], sealed))
print(np.round(flattering, 2), round(np.mean(flattering), 2))
print(np.round(honest, 2), round(np.mean(honest), 2))


# Practice and Review

more = RandomizedSearchCV(LGBMClassifier(subsample_freq=1, verbose=-1),
                          space, n_iter=200, cv=inner, scoring="accuracy",
                          random_state=0)
more.fit(X_small, coin)
outer = StratifiedKFold(5, shuffle=True, random_state=1)
nested_more = cross_val_score(more, X_small, coin, cv=outer,
                              scoring="accuracy")
print(round(more.best_score_, 2), round(nested_more.mean(), 2))

big = homes.sample(400, random_state=0)
X_big = big.drop(columns="bill")
flips = np.random.default_rng(1).permutation([0] * 200 + [1] * 200)
coin_big = pd.Series(flips, index=big.index)
outer = StratifiedKFold(5, shuffle=True, random_state=1)
search.fit(X_big, coin_big)
nested_big = cross_val_score(search, X_big, coin_big, cv=outer,
                             scoring="accuracy")
print(round(search.best_score_, 2), round(nested_big.mean(), 2))

from sklearn.linear_model import Ridge

ridge = GridSearchCV(Ridge(), {"alpha": [0.01, 0.1, 1, 10, 100]},
                     cv=inner, scoring="neg_mean_absolute_error")
outer = KFold(5, shuffle=True, random_state=1)
s = -cross_val_score(ridge, X, y, cv=outer,
                     scoring="neg_mean_absolute_error")
print(s.round(2), round(s.mean(), 2))
ridge.fit(X, y)
print(ridge.best_params_, round(-ridge.best_score_, 2))
