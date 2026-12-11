"""Chapter 5: LightGBM and CatBoost -- the code from the book, run top to bottom."""


# Training a LightGBM Model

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
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=0)

from lightgbm import LGBMRegressor

model = LGBMRegressor(n_estimators=300, learning_rate=0.1,
                      random_state=0, verbose=-1)
model.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, model.predict(X_val))))  # 43

for leaves in [3, 7, 15, 31, 63]:
    m = LGBMRegressor(n_estimators=300, learning_rate=0.1, num_leaves=leaves,
                      random_state=0, verbose=-1)
    m.fit(X_train, y_train)
    print(leaves, round(mean_absolute_error(y_val, m.predict(X_val))))

from catboost import CatBoostRegressor

cat = CatBoostRegressor(iterations=300, learning_rate=0.1, depth=3,
                        random_seed=0, verbose=0)
cat.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, cat.predict(X_val))))  # 33


# CatBoost and Native Categorical Handling

brands = ["Acer", "Apple", "Asus", "Dell", "HP", "Lenovo", "MSI", "Samsung"]
premium = dict(zip(brands, [0.85, 1.45, 0.95, 1.0, 0.95, 1.0, 1.1, 1.05]))

rng = np.random.default_rng(7)
laptops["brand"] = rng.choice(brands, n)
laptops["price"] = (value * laptops["brand"].map(premium)
                    + rng.normal(0, 40, n)).round().clip(lower=30)
print(laptops[["age", "ram", "tier", "brand", "price"]].head(3))

X = laptops.drop(columns="price")
y = laptops["price"]
Xb_train, Xb_val, yb_train, yb_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)
numbers = ["age", "ram", "storage", "screen", "tier", "battery"]

from xgboost import XGBRegressor
blind = XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=3,
                     random_state=0)
blind.fit(Xb_train[numbers], yb_train)
error = mean_absolute_error(yb_val, blind.predict(Xb_val[numbers]))
print(round(error))  # 96

wide_train = pd.get_dummies(Xb_train, columns=["brand"], dtype=int)
wide_val = pd.get_dummies(Xb_val, columns=["brand"], dtype=int)
print(wide_train.shape[1])  # 14

hot = XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=3,
                   random_state=0)
hot.fit(wide_train, yb_train)
print(round(mean_absolute_error(yb_val, hot.predict(wide_val))))  # 47

cat = CatBoostRegressor(iterations=300, learning_rate=0.1, depth=3,
                        random_seed=0, verbose=0, cat_features=["brand"])
cat.fit(Xb_train, yb_train)
print(round(mean_absolute_error(yb_val, cat.predict(Xb_val))))  # 44

train_cat = Xb_train.copy()
val_cat = Xb_val.copy()
train_cat["brand"] = train_cat["brand"].astype("category")
val_cat["brand"] = pd.Categorical(val_cat["brand"],
                                  categories=train_cat["brand"].cat.categories)

light = LGBMRegressor(n_estimators=300, learning_rate=0.1, num_leaves=15,
                      random_state=0, verbose=-1)
light.fit(train_cat, yb_train)
print(round(mean_absolute_error(yb_val, light.predict(val_cat))))  # 51


# Speed Versus Accuracy

def make_laptops(n, names, seed):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "age": r.integers(0, 7, n),
        "ram": r.choice([4, 8, 16, 32], n),
        "storage": r.choice([128, 256, 512, 1024], n),
        "screen": r.choice([13, 14, 15, 16], n),
        "tier": r.integers(1, 4, n),
        "battery": r.integers(60, 101, n)})
    new = (300 * d["tier"] + 15 * d["ram"]
           + 0.4 * d["storage"] + 40 * (d["screen"] - 13))
    worth = new * 0.82 ** d["age"] * (0.5 + d["battery"] / 200)
    model_names = [f"model_{i}" for i in range(names)]
    boost = dict(zip(model_names, r.uniform(0.7, 1.5, names)))
    d["model"] = r.choice(model_names, n)
    d["price"] = (worth * d["model"].map(boost)
                  + r.normal(0, 40, n)).round().clip(lower=30)
    return d

import time

big = make_laptops(200_000, 1, 3).drop(columns="model")
Xs = big.drop(columns="price")
ys = big["price"]
Xs_train, Xs_val, ys_train, ys_val = train_test_split(
    Xs, ys, test_size=0.25, random_state=0)

libraries = {"XGBoost": XGBRegressor(n_estimators=500, random_state=0),
             "LightGBM": LGBMRegressor(n_estimators=500, random_state=0,
                                       verbose=-1),
             "CatBoost": CatBoostRegressor(iterations=500, random_seed=0,
                                           verbose=0)}
for name, m in libraries.items():
    start = time.time()
    m.fit(Xs_train, ys_train)
    seconds = time.time() - start
    error = mean_absolute_error(ys_val, m.predict(Xs_val))
    print(name, round(seconds, 1), round(error, 1))

names = make_laptops(20_000, 150, 1)
Xn = names.drop(columns="price")
yn = names["price"]
Xn_train, Xn_val, yn_train, yn_val = train_test_split(
    Xn, yn, test_size=0.25, random_state=0)

wide_train = pd.get_dummies(Xn_train, columns=["model"], dtype=int)
wide_val = pd.get_dummies(Xn_val, columns=["model"], dtype=int)
wide_val = wide_val.reindex(columns=wide_train.columns, fill_value=0)
hot = XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=3,
                   random_state=0).fit(wide_train, yn_train)

cat_train = Xn_train.copy()
cat_val = Xn_val.copy()
cat_train["model"] = cat_train["model"].astype("category")
cat_val["model"] = pd.Categorical(cat_val["model"],
                                  categories=cat_train["model"].cat.categories)
light = LGBMRegressor(n_estimators=300, learning_rate=0.1, random_state=0,
                      verbose=-1).fit(cat_train, yn_train)

cat = CatBoostRegressor(iterations=300, learning_rate=0.1, depth=3,
                        random_seed=0, verbose=0, cat_features=["model"])
cat.fit(Xn_train, yn_train)

print(wide_train.shape[1],
      round(mean_absolute_error(yn_val, hot.predict(wide_val))),
      round(mean_absolute_error(yn_val, light.predict(cat_val))),
      round(mean_absolute_error(yn_val, cat.predict(Xn_val))))


# Practice and Review

for smallest in [40, 80]:
    m = LGBMRegressor(n_estimators=300, learning_rate=0.1,
                      min_child_samples=smallest, random_state=0, verbose=-1)
    m.fit(X_train, y_train)
    print(smallest, round(mean_absolute_error(y_val, m.predict(X_val))))

premium["Apple"] = 1.05
rng = np.random.default_rng(7)
laptops["brand"] = rng.choice(brands, n)
laptops["price"] = (value * laptops["brand"].map(premium)
                    + rng.normal(0, 40, n)).round().clip(lower=30)
X = laptops.drop(columns="price")
y = laptops["price"]
Xb_train, Xb_val, yb_train, yb_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)
wide_train = pd.get_dummies(Xb_train, columns=["brand"], dtype=int)
wide_val = pd.get_dummies(Xb_val, columns=["brand"], dtype=int)
settings = dict(n_estimators=300, learning_rate=0.1, max_depth=3,
                random_state=0)
blind = XGBRegressor(**settings).fit(Xb_train[numbers], yb_train)
hot = XGBRegressor(**settings).fit(wide_train, yb_train)
cat = CatBoostRegressor(iterations=300, learning_rate=0.1, depth=3,
                        random_seed=0, verbose=0, cat_features=["brand"])
cat.fit(Xb_train, yb_train)
print(round(mean_absolute_error(yb_val, blind.predict(Xb_val[numbers]))),
      round(mean_absolute_error(yb_val, hot.predict(wide_val))),
      round(mean_absolute_error(yb_val, cat.predict(Xb_val))))  # 55 45 40

thin = make_laptops(1000, 200, 2)
Xt = thin.drop(columns="price")
yt = thin["price"]
Xt_train, Xt_val, yt_train, yt_val = train_test_split(
    Xt, yt, test_size=0.25, random_state=0)
wide_train = pd.get_dummies(Xt_train, columns=["model"], dtype=int)
wide_val = pd.get_dummies(Xt_val, columns=["model"], dtype=int)
wide_val = wide_val.reindex(columns=wide_train.columns, fill_value=0)
hot = XGBRegressor(**settings).fit(wide_train, yt_train)
cat = CatBoostRegressor(iterations=300, learning_rate=0.1, depth=3,
                        random_seed=0, verbose=0, cat_features=["model"])
cat.fit(Xt_train, yt_train)
print(wide_train.shape[1],
      round(mean_absolute_error(yt_val, hot.predict(wide_val))),
      round(mean_absolute_error(yt_val, cat.predict(Xt_val))))  # 206 111 101
