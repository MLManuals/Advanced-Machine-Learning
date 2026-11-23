"""Chapter 3: Gradient Boosting From the Ground Up -- code from the book, run top to bottom."""


# Fitting a Model to the Mistakes
import pandas as pd
six = pd.DataFrame({"age": [1, 2, 3, 4, 5, 6],
                    "price": [900, 760, 640, 520, 460, 380]})

guess = six["price"].mean()
mistakes = six["price"] - guess
print(mistakes.tolist())

from sklearn.tree import DecisionTreeRegressor

stump = DecisionTreeRegressor(max_depth=1).fit(six[["age"]], mistakes)
print(stump.predict(six[["age"]]).round(1))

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

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

for model in [LinearRegression(), RandomForestRegressor(random_state=0)]:
    model.fit(X_train, y_train)
    print(round(mean_absolute_error(y_val, model.predict(X_val))))

start = y_train.mean()
train_guess = np.full(len(y_train), start)
val_guess = np.full(len(y_val), start)
print(round(start), round(mean_absolute_error(y_val, val_guess)))

rate = 0.1
for round_number in range(1, 301):
    mistakes = y_train - train_guess
    tree = DecisionTreeRegressor(max_depth=3, random_state=0)
    tree.fit(X_train, mistakes)
    train_guess = train_guess + rate * tree.predict(X_train)
    val_guess = val_guess + rate * tree.predict(X_val)
    if round_number in [1, 10, 50, 100, 300]:
        print(round_number, round(mean_absolute_error(y_val, val_guess)))

from sklearn.ensemble import GradientBoostingRegressor
booster = GradientBoostingRegressor(n_estimators=300, learning_rate=0.1,
                                    max_depth=3, random_state=0)
booster.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, booster.predict(X_val))))
