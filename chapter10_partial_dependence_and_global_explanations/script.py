"""Chapter 10: Partial Dependence and Global Explanations -- the code from the book, run top to bottom."""


# Opening

# %pip install shap  # run this line in a notebook

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor

rng = np.random.default_rng(21)
n = 4000
cards = pd.DataFrame({
    "income": rng.integers(18, 151, n) * 1000,
    "employed": rng.integers(0, 31, n),
    "debt": (rng.gamma(2.0, 2600, n)).round(-2),
    "missed": rng.choice([0, 0, 0, 1, 1, 2, 3], n),
    "account_age": rng.integers(0, 26, n),
    "cards": rng.integers(1, 9, n)})
earned = (0.12 * np.minimum(cards["income"], 90000)
          + 0.05 * np.maximum(0, cards["income"] - 90000))
per_miss = (1500 - 0.012 * cards["income"]).clip(lower=0)
cards["limit"] = (1200 + earned + 150 * cards["employed"]
                  - 0.2 * cards["debt"] - cards["missed"] * per_miss
                  + 100 * cards["account_age"] - 120 * cards["cards"]
                  + rng.normal(0, 300, n)).round(-1).clip(lower=0)

X = cards.drop(columns="limit")
y = cards["limit"]
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)
model = LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=0,
                      verbose=-1)
model.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, model.predict(X_val))))  # 320


# What Partial Dependence Plots Show

for amount in [20000, 60000, 100000, 140000]:
    pretend = X_val.copy()
    pretend["income"] = amount
    print(amount, round(model.predict(pretend).mean()))

from sklearn.inspection import partial_dependence

curve = partial_dependence(model, X_val.astype(float), ["income"],
                           grid_resolution=5, kind="average")
print([round(v) for v in curve["grid_values"][0]])
print([round(v) for v in curve["average"][0]])


# Building a Partial Dependence Plot

for n_missed in [0, 1, 2, 3]:
    pretend = X_val.copy()
    pretend["missed"] = n_missed
    print(n_missed, round(model.predict(pretend).mean()))


# Individual Conditional Expectation

def line(applicant):
    out = []
    for n_missed in [0, 1, 2, 3]:
        row = applicant.copy()
        row["missed"] = n_missed
        out.append(round(model.predict(pd.DataFrame([row]))[0]))
    return out

typical = X_val.iloc[0].copy()
typical[["employed", "debt", "account_age", "cards"]] = [10, 6000, 10, 3]
for amount in [25000, 70000, 140000]:
    person = typical.copy()
    person["income"] = amount
    print(amount, line(person))

sample = X_val.sample(60, random_state=1)
drops = []
for _, person in sample.iterrows():
    first, last = line(person)[0], line(person)[3]
    drops.append((first - last) / 3)
drops = pd.Series(drops, index=sample.index)
poor = sample["income"] < 50000
rich = sample["income"] > 100000
print(round(drops.median()), round(drops[poor].mean()), round(drops[rich].mean()))


# Global Feature Importance Revisited

from sklearn.inspection import permutation_importance

gain = LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=0,
                     verbose=-1, importance_type="gain").fit(X_train, y_train)
shuffled = permutation_importance(model, X_val, y_val, n_repeats=10,
                                  random_state=0,
                                  scoring="neg_mean_absolute_error")
shap_values = shap.TreeExplainer(model).shap_values(X_val)
share = gain.feature_importances_ / gain.feature_importances_.sum() * 100
ranking = pd.DataFrame({
    "gain": share.round(1),
    "permutation": shuffled.importances_mean.round(),
    "shap": np.abs(shap_values).mean(axis=0).round()}, index=X.columns)
print(ranking.to_string())


# Practice and Review

for amount in [0, 5000, 10000, 15000, 20000]:
    pretend = X_val.copy()
    pretend["debt"] = amount
    print(amount, round(model.predict(pretend).mean()))

def job_line(applicant):
    out = []
    for years in [0, 10, 20, 30]:
        row = applicant.copy()
        row["employed"] = years
        out.append(round(model.predict(pd.DataFrame([row]))[0]))
    return out

for amount in [25000, 70000, 140000]:
    person = typical.copy()
    person["income"] = amount
    print(amount, job_line(person))
