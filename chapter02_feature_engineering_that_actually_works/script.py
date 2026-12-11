"""Chapter 2: Feature Engineering That Actually Works -- the code from the book, run top to bottom."""


# Why Features Matter Most

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 400
flats = pd.DataFrame({
    "area": rng.integers(30, 121, n),
    "rooms": rng.integers(1, 5, n),
    "station_km": rng.uniform(0.1, 5, n).round(1),
    "built": rng.integers(1900, 2021, n),
    "centre": rng.integers(0, 2, n)})

era_bonus = np.select([flats["built"] < 1950, flats["built"] < 1990],
                      [250, -150], 0)
rent = (500 + 10 * flats["area"]
        + 10 * flats["area"] * flats["centre"]
        + 1200 * np.exp(-flats["station_km"])
        + 6 * flats["area"] / flats["rooms"]
        + era_bonus
        + rng.normal(0, 60, n))
flats["rent"] = rent.round(-1)
print(flats.head())

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

def score(columns):
    train, val = train_test_split(flats, test_size=0.25, random_state=0)
    model = LinearRegression().fit(train[columns], train["rent"])
    return round(mean_absolute_error(val["rent"], model.predict(val[columns])))

base = ["area", "rooms", "station_km", "built", "centre"]
print(score(base))  # 188

from sklearn.ensemble import RandomForestRegressor

train, val = train_test_split(flats, test_size=0.25, random_state=0)
forest = RandomForestRegressor(random_state=0).fit(train[base], train["rent"])
print(round(mean_absolute_error(val["rent"], forest.predict(val[base]))))  # 154


# Interaction and Polynomial Features

flats["area_x_centre"] = flats["area"] * flats["centre"]
step1 = base + ["area_x_centre"]
print(score(step1))  # 161

train, val = train_test_split(flats, test_size=0.25, random_state=0)
model = LinearRegression().fit(train[step1], train["rent"])
errors = val["rent"] - model.predict(val[step1])
bands = pd.cut(val["station_km"], bins=[0, 1, 2, 3, 4, 5])
print(errors.groupby(bands, observed=True).mean().round())

flats["station_km_sq"] = flats["station_km"] ** 2
step2 = step1 + ["station_km_sq"]
print(score(step2))  # 133


# Binning Continuous Values

train, val = train_test_split(flats, test_size=0.25, random_state=0)
model = LinearRegression().fit(train[step2], train["rent"])
leftover = flats["rent"] - model.predict(flats[step2])
decade = flats["built"] // 10 * 10
print(leftover.groupby(decade).mean().round())

flats["era"] = pd.cut(flats["built"], bins=[1900, 1950, 1990, 2021],
                      labels=["old", "middle", "new"], right=False)
print(flats["era"].value_counts())

eras = pd.get_dummies(flats["era"], prefix="era", dtype=int)
flats = flats.join(eras)
step3 = step2 + list(eras.columns)
print(score(step3))  # 93


# Building Domain-Specific Features

flats["area_per_room"] = flats["area"] / flats["rooms"]
step4 = step3 + ["area_per_room"]
print(score(step4))  # 62


# A Feature Engineering Checklist

def add_features(d):
    d = d.copy()
    d["area_x_centre"] = d["area"] * d["centre"]
    d["station_km_sq"] = d["station_km"] ** 2
    d["era_old"] = (d["built"] < 1950).astype(int)
    d["era_middle"] = d["built"].between(1950, 1989).astype(int)
    d["area_per_room"] = d["area"] / d["rooms"]
    return d

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import cross_val_score

model = make_pipeline(FunctionTransformer(add_features), LinearRegression())
scores = cross_val_score(model, flats[base], flats["rent"], cv=5,
                         scoring="neg_mean_absolute_error")
print(round(-scores.mean()))  # 60


# Practice and Review

ideas = {"interaction": ["area_x_centre"],
         "curve": ["station_km_sq"],
         "era bins": list(eras.columns),
         "area per room": ["area_per_room"]}
for name, cols in ideas.items():
    kept = [c for c in step4 if c not in cols]
    print(name, score(kept))

flats["station_exp"] = np.exp(-flats["station_km"])
step_exp = [c if c != "station_km_sq" else "station_exp" for c in step4]
print(score(step_exp))  # 51

flats["era_q"] = pd.qcut(flats["built"], 3)
print(flats["era_q"].value_counts().sort_index())

equal = pd.get_dummies(flats["era_q"], prefix="eq", dtype=int)
flats = flats.join(equal)
no_era = [c for c in step4 if not c.startswith("era_")]
print(score(no_era + list(equal.columns)))  # 93
