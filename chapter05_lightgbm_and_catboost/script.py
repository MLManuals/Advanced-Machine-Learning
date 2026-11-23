"""Chapter 5: LightGBM and CatBoost -- code from the book, run top to bottom."""

import pandas as pd
from sklearn.metrics import mean_absolute_error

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

# Training a LightGBM Model
from lightgbm import LGBMRegressor

model = LGBMRegressor(n_estimators=300, learning_rate=0.1,
                      random_state=0, verbose=-1)
model.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, model.predict(X_val))))

for leaves in [3, 7, 15, 31, 63]:
    m = LGBMRegressor(n_estimators=300, learning_rate=0.1, num_leaves=leaves,
                      random_state=0, verbose=-1)
    m.fit(X_train, y_train)
    print(leaves, round(mean_absolute_error(y_val, m.predict(X_val))))

from catboost import CatBoostRegressor

cat = CatBoostRegressor(iterations=300, learning_rate=0.1, depth=3,
                        random_seed=0, verbose=0)
cat.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, cat.predict(X_val))))

brands = ["Acer", "Apple", "Asus", "Dell", "HP", "Lenovo", "MSI", "Samsung"]
premium = dict(zip(brands, [0.85, 1.45, 0.95, 1.0, 0.95, 1.0, 1.1, 1.05]))

rng = np.random.default_rng(7)
laptops["brand"] = rng.choice(brands, n)
laptops["price"] = (value * laptops["brand"].map(premium)
                    + rng.normal(0, 40, n)).round().clip(lower=30)
print(laptops[["age", "ram", "tier", "brand", "price"]].head(3))

X = laptops.drop(columns="price")
y = laptops["price"]
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25,
                                                  random_state=0)
numbers = ["age", "ram", "storage", "screen", "tier", "battery"]

from xgboost import XGBRegressor
blind = XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=3,
                     random_state=0)
blind.fit(X_train[numbers], y_train)
print(round(mean_absolute_error(y_val, blind.predict(X_val[numbers]))))

wide_train = pd.get_dummies(X_train, columns=["brand"], dtype=int)
wide_val = pd.get_dummies(X_val, columns=["brand"], dtype=int)
print(wide_train.shape[1])

hot = XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=3,
                   random_state=0)
hot.fit(wide_train, y_train)
print(round(mean_absolute_error(y_val, hot.predict(wide_val))))

cat = CatBoostRegressor(iterations=300, learning_rate=0.1, depth=3,
                        random_seed=0, verbose=0, cat_features=["brand"])
cat.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, cat.predict(X_val))))

train_cat = X_train.copy()
val_cat = X_val.copy()
train_cat["brand"] = train_cat["brand"].astype("category")
val_cat["brand"] = pd.Categorical(val_cat["brand"],
                                  categories=train_cat["brand"].cat.categories)

light = LGBMRegressor(n_estimators=300, learning_rate=0.1, num_leaves=15,
                      random_state=0, verbose=-1)
light.fit(train_cat, y_train)
print(round(mean_absolute_error(y_val, light.predict(val_cat))))
