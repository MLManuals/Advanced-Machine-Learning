"""Chapter 9: Opening the Black Box with SHAP -- the code from the book, run top to bottom."""


# Why Black-Box Models Need Explaining

# %pip install shap  # run this line in a notebook

import numpy as np
import pandas as pd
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
print(cards.head(3).to_string(index=False))

X = cards.drop(columns="limit")
y = cards["limit"]
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)

model = LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=0,
                      verbose=-1)
model.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, model.predict(X_val))))  # 320


# How SHAP Values Work

from itertools import permutations

def bank(high_income, long_job, missed):
    penalty = (5000 - 4000 * high_income) * missed
    return 7000 + 6000 * high_income + 2000 * long_job - penalty

applicant = {"income": 1, "job": 0, "missed": 1}
print(bank(1, 0, 1))  # 12000

everyone = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]

def known(features):
    matching = [bank(a, b, c) for a, b, c in everyone
                if all(dict(income=a, job=b, missed=c)[f] == applicant[f]
                       for f in features)]
    return sum(matching) / len(matching)

for group in [(), ("income",), ("job",), ("missed",), ("income", "job"),
              ("income", "missed"), ("job", "missed"), ("income", "job", "missed")]:
    print(len(group), " and ".join(group) or "nothing", round(known(group)))

totals = {"income": 0, "job": 0, "missed": 0}
for order in permutations(["income", "job", "missed"]):
    added = {}
    for i, feature in enumerate(order):
        added[feature] = known(order[:i + 1]) - known(order[:i])
        totals[feature] += added[feature]
    print(" ".join(order), [round(added[f]) for f in ["income", "job", "missed"]])
print({f: round(t / 6) for f, t in totals.items()})


# Explaining a Single Prediction

import shap

explainer = shap.TreeExplainer(model)
values = explainer.shap_values(X_val)
print(round(explainer.expected_value))  # 11812

predicted = model.predict(X_val)
refused = int(np.argsort(predicted)[12])
print(X_val.iloc[refused].astype(int).to_string())
print(round(predicted[refused]))

reasons = pd.Series(values[refused], index=X.columns)
print(reasons.round().to_string())
print(round(explainer.expected_value + reasons.sum()))


# Explaining the Whole Model

strength = pd.Series(np.abs(values).mean(axis=0), index=X.columns)
print(strength.sort_values(ascending=False).round().to_string())

band = pd.cut(X_val["income"], [0, 40000, 70000, 100000, 200000],
              labels=["under 40k", "40 to 70k", "70 to 100k", "over 100k"])
missed_effect = pd.DataFrame({"effect": values[:, list(X.columns).index("missed")],
                              "band": band.values,
                              "missed": X_val["missed"].values})
print(missed_effect[missed_effect["missed"] > 0]
      .groupby("band", observed=True)["effect"].mean().round().to_string())


# Reading Summary Plots

shap.summary_plot(values, X_val)


# Practice and Review

liked = int(np.argsort(predicted)[-1])
print(pd.DataFrame({"value": X_val.iloc[liked].astype(int),
                    "shap": values[liked].round()}).to_string())
print(round(predicted[liked]))

def bank(high_income, long_job, missed):
    return 7000 + 6000 * high_income + 2000 * long_job - 3000 * missed

totals = {"income": 0, "job": 0, "missed": 0}
for order in permutations(["income", "job", "missed"]):
    added = {}
    for i, feature in enumerate(order):
        added[feature] = known(order[:i + 1]) - known(order[:i])
        totals[feature] += added[feature]
    print(" ".join(order), [round(added[f]) for f in ["income", "job", "missed"]])
print({f: round(t / 6) for f, t in totals.items()})
