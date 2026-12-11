"""Chapter 11: Stacking Models Together -- the code from the book, run top to bottom."""


# Why Combine Different Models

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
print(homes.head(3))

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor

X = homes.drop(columns="bill")
y = homes["bill"]
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)

def mae(predicted):
    return round(mean_absolute_error(y_val, predicted), 1)

def make_boost():
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1)

linear = LinearRegression().fit(X_train, y_train)
boost = make_boost().fit(X_train, y_train)
p_linear = linear.predict(X_val)
p_boost = boost.predict(X_val)
print(mae(p_linear), mae(p_boost), mae(np.full(len(y_val), y_train.mean())))

err_linear = (y_val - p_linear).abs()
err_boost = (y_val - p_boost).abs()
print(round(np.corrcoef(y_val - p_linear, y_val - p_boost)[0, 1], 2))
print((err_linear < err_boost).sum(), "of", len(y_val))

works = (X_val["heat_pump"] == 1) & (X_val["insulation"] >= 4)
for name, rows in [("pump works", works), ("all others", ~works)]:
    print(name, rows.sum(), round(err_linear[rows].mean(), 1),
          round(err_boost[rows].mean(), 1))


# Voting Revisited

print(mae((p_linear + p_boost) / 2))

for w in [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1]:
    blend = w * p_linear + (1 - w) * p_boost
    print(w, round(mean_absolute_error(y_val, blend), 2))

from sklearn.ensemble import VotingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def make_knn():
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10))

knn = make_knn().fit(X_train, y_train)
vote = VotingRegressor([("linear", LinearRegression()),
                        ("boost", make_boost()),
                        ("knn", make_knn())]).fit(X_train, y_train)
print(mae(knn.predict(X_val)), mae(vote.predict(X_val)))


# Building a Stacked Model

seen = pd.DataFrame({"linear": linear.predict(X_train),
                     "boost": boost.predict(X_train)})
meta = LinearRegression().fit(seen, y_train)
print(meta.coef_.round(2))

fresh = pd.DataFrame({"linear": p_linear, "boost": p_boost})
print(mae(meta.predict(fresh)))

print(round(mean_absolute_error(y_train, seen["linear"]), 1),
      round(mean_absolute_error(y_train, seen["boost"]), 1))


# Training the Meta Model Correctly

from sklearn.model_selection import cross_val_predict

honest = pd.DataFrame({
    "linear": cross_val_predict(LinearRegression(), X_train, y_train, cv=5),
    "boost": cross_val_predict(make_boost(), X_train, y_train, cv=5)})
print(round(mean_absolute_error(y_train, honest["linear"]), 1),
      round(mean_absolute_error(y_train, honest["boost"]), 1))

meta = LinearRegression().fit(honest, y_train)
print(meta.coef_.round(2))
print(mae(meta.predict(fresh)))

from sklearn.ensemble import StackingRegressor

stack = StackingRegressor([("linear", LinearRegression()),
                           ("boost", make_boost())],
                          final_estimator=LinearRegression(), cv=5)
stack.fit(X_train, y_train)
print(stack.final_estimator_.coef_.round(2), mae(stack.predict(X_val)))

stack3 = StackingRegressor([("linear", LinearRegression()),
                            ("boost", make_boost()),
                            ("knn", make_knn())],
                           final_estimator=LinearRegression(), cv=5)
stack3.fit(X_train, y_train)
print(stack3.final_estimator_.coef_.round(2), mae(stack3.predict(X_val)))

home = X_val.loc[[672]]
print(stack3.transform(home).round(1))
print(round(stack3.final_estimator_.intercept_, 1))
print(round(stack3.predict(home)[0]), y_val.loc[672])


# When Stacking Helps and When It Does Not

from sklearn.model_selection import RepeatedKFold, cross_val_score

folds = RepeatedKFold(n_splits=5, n_repeats=4, random_state=0)

def fold_scores(model):
    return -cross_val_score(model, X, y, cv=folds,
                            scoring="neg_mean_absolute_error")

s_linear = fold_scores(LinearRegression())
s_boost = fold_scores(make_boost())
s_stack = fold_scores(stack)
print(round(s_linear.mean(), 2), round(s_boost.mean(), 2),
      round(s_stack.mean(), 2))
print((s_stack < np.minimum(s_linear, s_boost)).sum(), "of", len(s_stack))

from sklearn.ensemble import RandomForestRegressor

twins = StackingRegressor([("boost", make_boost()),
                           ("forest", RandomForestRegressor(300, random_state=0))],
                          final_estimator=LinearRegression(), cv=5)
twins.fit(X_train, y_train)
print(mae(twins.estimators_[1].predict(X_val)))
print(twins.final_estimator_.coef_.round(2), mae(twins.predict(X_val)))

def add_saving(data):
    works = (data["heat_pump"] == 1) & (data["insulation"] >= 4)
    return data.assign(pump_saving=works * data["area"])

better = LinearRegression().fit(add_saving(X_train), y_train)
print(mae(better.predict(add_saving(X_val))))


# Practice and Review

from sklearn.linear_model import RidgeCV

ridge = StackingRegressor([("linear", LinearRegression()),
                           ("boost", make_boost())],
                          final_estimator=RidgeCV(), cv=5)
ridge.fit(X_train, y_train)
print(ridge.final_estimator_.coef_.round(2), mae(ridge.predict(X_val)))

through = StackingRegressor([("linear", LinearRegression()),
                             ("boost", make_boost())],
                            final_estimator=LinearRegression(), cv=5,
                            passthrough=True)
through.fit(X_train, y_train)
weights = through.final_estimator_.coef_[:2]
print(weights.round(2), mae(through.predict(X_val)))

def make_small():
    return LGBMRegressor(n_estimators=300, learning_rate=0.05,
                         num_leaves=3, verbose=-1)

small = make_small().fit(X_train, y_train)
p_small = small.predict(X_val)
print(round(np.corrcoef(y_val - p_linear, y_val - p_small)[0, 1], 2))
alike = StackingRegressor([("linear", LinearRegression()),
                           ("boost", make_small())],
                          final_estimator=LinearRegression(), cv=5)
alike.fit(X_train, y_train)
print(mae(p_small), mae(alike.predict(X_val)))
