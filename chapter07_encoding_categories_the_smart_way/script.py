"""Chapter 7: Encoding Categories the Smart Way -- the code from the book, run top to bottom."""


# Where One-Hot Encoding Breaks Down

# %pip install catboost  # run this line in a notebook

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor

rng = np.random.default_rng(11)
n = 6000
codes = [f"{c:04d}" for c in range(1000, 1300)]
busy = np.r_[np.full(60, 0.80 / 60), np.full(240, 0.20 / 240)]
area = dict(zip(codes, rng.normal(0, 110, 300).round()))

bikes = pd.DataFrame({
    "age": rng.integers(0, 16, n),
    "frame": rng.choice([46, 50, 54, 58, 62], n),
    "gears": rng.choice([1, 3, 7, 11, 18, 21], n),
    "condition": rng.integers(1, 6, n),
    "postcode": rng.choice(codes, n, p=busy)})
base = 320 + 11 * bikes["gears"] + 70 * bikes["condition"] + 2 * bikes["frame"]
bikes["price"] = (base * 0.95 ** bikes["age"]
                  + bikes["postcode"].map(area)
                  + rng.normal(0, 25, n)).round()
print(bikes.head(3).to_string(index=False))

counts = bikes["postcode"].value_counts()
print(bikes["postcode"].nunique(), counts.max(), int(counts.median()),
      (counts <= 5).sum())  # 298 101 5 151

X = bikes.drop(columns="price")
y = bikes["price"]
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)
numbers = ["age", "frame", "gears", "condition"]

def model():
    return LGBMRegressor(n_estimators=400, learning_rate=0.05,
                         random_state=0, verbose=-1)

blind = model().fit(X_train[numbers], y_train)
print(round(mean_absolute_error(y_val, blind.predict(X_val[numbers]))))  # 85

wide_train = pd.get_dummies(X_train[numbers + ["postcode"]],
                            columns=["postcode"], dtype=int)
wide_val = pd.get_dummies(X_val[numbers + ["postcode"]],
                          columns=["postcode"], dtype=int)
wide_val = wide_val.reindex(columns=wide_train.columns, fill_value=0)
hot = model().fit(wide_train, y_train)
print(wide_train.shape[1],
      round(mean_absolute_error(y_val, hot.predict(wide_val))))  # 296 36


# Target Encoding

means = y_train.groupby(X_train["postcode"]).mean().round()
print(means.head(4).to_string())

average = y_train.mean()

def with_mean(frame, table):
    out = frame[numbers].copy()
    out["postcode_mean"] = frame["postcode"].map(table).fillna(average)
    return out

naive = model().fit(with_mean(X_train, means), y_train)
print(round(mean_absolute_error(y_train, naive.predict(with_mean(X_train, means)))),
      round(mean_absolute_error(y_val, naive.predict(with_mean(X_val, means)))))

from sklearn.preprocessing import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold

def encoded_model(parts=5):
    inner = KFold(parts, shuffle=True, random_state=0)
    return make_pipeline(
        ColumnTransformer([("te", TargetEncoder(target_type="continuous", cv=inner),
                            ["postcode"])], remainder="passthrough"),
        model())

safe = encoded_model().fit(X_train[numbers + ["postcode"]], y_train)
print(round(mean_absolute_error(y_val, safe.predict(X_val[numbers + ["postcode"]]))))

wider = encoded_model(parts=20).fit(X_train[numbers + ["postcode"]], y_train)
guess = wider.predict(X_val[numbers + ["postcode"]])
print(round(mean_absolute_error(y_val, guess)))  # 33


# Leave-One-Out Encoding

group_total = y_train.groupby(X_train["postcode"]).transform("sum")
group_size = X_train.groupby("postcode")["age"].transform("count")
left_out = ((group_total - y_train) / (group_size - 1)).fillna(average)

loo_train = X_train[numbers].copy()
loo_train["postcode_mean"] = left_out
m = model().fit(loo_train, y_train)
print(round(mean_absolute_error(y_train, m.predict(loo_train))),
      round(mean_absolute_error(y_val, m.predict(with_mean(X_val, means)))))


# Handling High-Cardinality Features

rare = X_val["postcode"].map(X_train["postcode"].value_counts()).fillna(0) <= 5
totals = y_train.groupby(X_train["postcode"]).sum()
sizes = X_train["postcode"].value_counts()

for k in [0, 5, 20, 50]:
    smoothed = (totals + k * average) / (sizes + k)
    m = model().fit(with_mean(X_train, smoothed), y_train)
    guess = m.predict(with_mean(X_val, smoothed))
    print(k, round(mean_absolute_error(y_val[rare], guess[rare.values])),
          round(mean_absolute_error(y_val[~rare], guess[(~rare).values])))

common = sizes[sizes >= 20].index

def grouped(frame):
    out = frame[numbers + ["postcode"]].copy()
    out["postcode"] = out["postcode"].where(out["postcode"].isin(common), "other")
    return pd.get_dummies(out, columns=["postcode"], dtype=int)

g_train = grouped(X_train)
g_val = grouped(X_val).reindex(columns=g_train.columns, fill_value=0)
m = model().fit(g_train, y_train)
print(g_train.shape[1], round(mean_absolute_error(y_val, m.predict(g_val))))  # 65 36

sizes_all = X_train["postcode"].value_counts()

def with_count(frame):
    out = frame[numbers].copy()
    out["postcode_count"] = frame["postcode"].map(sizes_all).fillna(0)
    return out

m = model().fit(with_count(X_train), y_train)
print(round(mean_absolute_error(y_val, m.predict(with_count(X_val)))))  # 72

from catboost import CatBoostRegressor

native = CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6,
                           random_seed=0, verbose=0, cat_features=["postcode"])
native.fit(X_train[numbers + ["postcode"]], y_train)
guess = native.predict(X_val[numbers + ["postcode"]])
print(round(mean_absolute_error(y_val, guess)))  # 32


# Avoiding Encoding Leakage

rng = np.random.default_rng(5)
bikes["seller"] = [f"s{i}" for i in rng.integers(0, 1500, n)]
X = bikes.drop(columns="price")
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)

seller_means = y_train.groupby(X_train["seller"]).mean()

def with_seller(frame):
    out = frame[numbers].copy()
    out["seller_mean"] = frame["seller"].map(seller_means).fillna(average)
    return out

m = model().fit(with_seller(X_train), y_train)
print(round(mean_absolute_error(y_train, m.predict(with_seller(X_train)))),
      round(mean_absolute_error(y_val, m.predict(with_seller(X_val)))))

honest = make_pipeline(
    ColumnTransformer([("te", TargetEncoder(target_type="continuous",
                                            cv=KFold(5, shuffle=True, random_state=0)),
                        ["seller"])], remainder="passthrough"),
    model())
honest.fit(X_train[numbers + ["seller"]], y_train)
guess = honest.predict(X_val[numbers + ["seller"]])
print(round(mean_absolute_error(y_val, guess)))  # 86


# Practice and Review

rng = np.random.default_rng(5)
bikes["seller"] = [f"s{i}" for i in rng.integers(0, 50, n)]
X = bikes.drop(columns="price")
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)
seller_means = y_train.groupby(X_train["seller"]).mean()
m = model().fit(with_seller(X_train), y_train)
print(round(mean_absolute_error(y_train, m.predict(with_seller(X_train)))),
      round(mean_absolute_error(y_val, m.predict(with_seller(X_val)))))  # 66 87

X = bikes.drop(columns=["price", "seller"])
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)
for k in [0, 1, 2, 3, 5, 10]:
    smoothed = (totals + k * average) / (sizes + k)
    m = model().fit(with_mean(X_train, smoothed), y_train)
    guess = m.predict(with_mean(X_val, smoothed))
    print(k, round(mean_absolute_error(y_val[rare], guess[rare.values])),
          round(mean_absolute_error(y_val, guess), 1))

for bar in [5, 20, 50]:
    common = sizes[sizes >= bar].index
    g_train = grouped(X_train)
    g_val = grouped(X_val).reindex(columns=g_train.columns, fill_value=0)
    m = model().fit(g_train, y_train)
    print(bar, g_train.shape[1],
          round(mean_absolute_error(y_val, m.predict(g_val)), 1))
