"""Chapter 3: Gradient Boosting From the Ground Up -- the code from the book, run top to bottom."""


# Fitting a Model to the Mistakes

import pandas as pd
six = pd.DataFrame({"age": [1, 2, 3, 4, 5, 6],
                    "price": [900, 760, 640, 520, 460, 380]})

guess = six["price"].mean()
mistakes = six["price"] - guess
print(mistakes.tolist())  # [290.0, 150.0, 30.0, -90.0, -150.0, -230.0]

from sklearn.tree import DecisionTreeRegressor

stump = DecisionTreeRegressor(max_depth=1).fit(six[["age"]], mistakes)
print(stump.predict(six[["age"]]).round(1))


# A Simple Gradient Boosting Example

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
print(round(start), round(mean_absolute_error(y_val, val_guess)))  # 574 251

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
print(round(mean_absolute_error(y_val, booster.predict(X_val))))  # 37

for depth in [1, 2, 3, 5, 8]:
    model = GradientBoostingRegressor(n_estimators=300, max_depth=depth,
                                      random_state=0).fit(X_train, y_train)
    train_error = mean_absolute_error(y_train, model.predict(X_train))
    val_error = mean_absolute_error(y_val, model.predict(X_val))
    print(depth, round(train_error), round(val_error))

for rate in [1.0, 0.5, 0.1, 0.01]:
    model = GradientBoostingRegressor(n_estimators=500, learning_rate=rate,
                                      max_depth=3, random_state=0)
    model.fit(X_train, y_train)
    errors = [round(mean_absolute_error(y_val, p))
              for p in model.staged_predict(X_val)]
    print(rate, errors[9], errors[49], errors[499])


# Practice and Review

after_two = pd.Series([900, 740, 740, 426.7, 426.7, 426.7])
mistakes = six["price"] - after_two
stump = DecisionTreeRegressor(max_depth=1).fit(six[["age"]], mistakes)
after_three = after_two + stump.predict(six[["age"]])
print(after_three.round(1).tolist())
print(round((six["price"] - after_three).abs().mean(), 1))

def boost(rate, depth=3, rounds=300):
    train_guess = np.full(len(y_train), y_train.mean())
    val_guess = np.full(len(y_val), y_train.mean())
    errors = []
    for r in range(rounds):
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0)
        tree.fit(X_train, y_train - train_guess)
        train_guess = train_guess + rate * tree.predict(X_train)
        val_guess = val_guess + rate * tree.predict(X_val)
        errors.append(round(mean_absolute_error(y_val, val_guess)))
    return errors

for rate in [0.3, 0.03]:
    errors = boost(rate)
    first_40 = next(i + 1 for i, e in enumerate(errors) if e <= 40)
    print(rate, [errors[i - 1] for i in [1, 10, 50, 100, 300]], first_40)

errors = boost(0.1, depth=1)
print([errors[i - 1] for i in [1, 10, 50, 100, 300]])
