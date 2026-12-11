"""Chapter 15: Your Advanced Machine Learning Project -- the code from the book, run top to bottom."""


# Choosing a Real-World Problem

# %pip install shap  # run this line in a notebook

import numpy as np
import pandas as pd

rng = np.random.default_rng(17)
m = 3000
names = ["Pomelo", "Nimbus", "Vartek", "Koto", "Elm", "Drift", "Suno", "Mica"]
brands = rng.choice(names, m, p=[.22, .20, .15, .12, .10, .09, .07, .05])
flagship = np.isin(brands, ["Pomelo", "Nimbus"])
prices = {"Pomelo": 780, "Nimbus": 720, "Vartek": 430, "Koto": 390,
          "Elm": 350, "Drift": 300, "Suno": 260, "Mica": 220}
start_price = pd.Series(brands).map(prices).to_numpy()
age = rng.integers(0, 49, m)
retain = np.where(flagship, 0.975, 0.95)
storage = rng.choice([64, 128, 256, 512], m, p=[.35, .35, .22, .08])
battery = rng.integers(70, 101, m)
screen = np.round(rng.uniform(5.0, 6.9, m), 1)
condition = rng.integers(1, 6, m)
price = (start_price * retain ** age * (0.55 + 0.09 * condition)
         + 0.25 * storage + 60 * (screen - 5.0) + 1.5 * (battery - 70)
         + rng.normal(0, 25, m)).round().clip(min=15)
phones = pd.DataFrame({"brand": brands, "age": age, "storage": storage,
                       "battery": battery, "screen": screen,
                       "condition": condition, "price": price.astype(int)})
print(phones.head(3).to_string(index=False))


# Engineering Features That Matter

from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor

X = phones.drop(columns="price")
y = phones["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,
                                                    random_state=0)

numbers = ["age", "storage", "battery", "screen", "condition"]
plain = LGBMRegressor(n_estimators=400, learning_rate=0.05, verbose=-1)
plain.fit(X_train[numbers], y_train)
print(round(mean_absolute_error(y_test, plain.predict(X_test[numbers])), 1))

from sklearn.preprocessing import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def build_pipeline():
    folds = KFold(5, shuffle=True, random_state=0)
    brand_encoder = TargetEncoder(target_type="continuous", cv=folds)
    encode = ColumnTransformer([("brand", brand_encoder, ["brand"])],
                               remainder="passthrough")
    model = LGBMRegressor(n_estimators=400, learning_rate=0.05, verbose=-1)
    return Pipeline([("encode", encode), ("model", model)])

pipeline = build_pipeline().fit(X_train, y_train)
print(round(mean_absolute_error(y_test, pipeline.predict(X_test)), 1))

def add_wear(frame):
    return frame.assign(wear=frame["age"] * (6 - frame["condition"]))

richer = build_pipeline().fit(add_wear(X_train), y_train)
print(round(mean_absolute_error(y_test, richer.predict(add_wear(X_test))), 1))


# Building and Tuning a Boosted Model

from sklearn.model_selection import GridSearchCV, cross_val_score

grid = {"model__num_leaves": [7, 15, 31],
        "model__learning_rate": [0.03, 0.05, 0.1]}
search = GridSearchCV(build_pipeline(), grid,
                      cv=KFold(5, shuffle=True, random_state=0),
                      scoring="neg_mean_absolute_error")
nested = -cross_val_score(search, X, y,
                          cv=KFold(5, shuffle=True, random_state=1),
                          scoring="neg_mean_absolute_error")
print([round(float(s), 1) for s in nested])
print(round(nested.mean(), 1))

search.fit(X, y)
print(search.best_params_)
print(round(-search.best_score_, 1))


# Explaining Your Results With SHAP

import shap

encoder = TargetEncoder(target_type="continuous",
                        cv=KFold(5, shuffle=True, random_state=0))
train_brand = np.asarray(encoder.fit_transform(X_train[["brand"]], y_train))
test_brand = np.asarray(encoder.transform(X_test[["brand"]]))
train_e = X_train.drop(columns="brand").copy()
train_e.insert(0, "brand_value", train_brand.reshape(-1))
test_e = X_test.drop(columns="brand").copy()
test_e.insert(0, "brand_value", test_brand.reshape(-1))

final = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=7,
                      verbose=-1)
final.fit(train_e, y_train)
explainer = shap.TreeExplainer(final)
shap_values = np.asarray(explainer.shap_values(test_e))
strength = np.abs(shap_values).mean(axis=0)
ranking = sorted(zip(test_e.columns, strength), key=lambda pair: -pair[1])
for name, value in ranking:
    print(name, round(float(value), 1))

phone = int(np.argsort(final.predict(test_e))[700])
one = test_e.iloc[[phone]]
print("brand:", X_test.iloc[phone]["brand"],
      " actual:", int(y_test.iloc[phone]),
      " predicted:", int(final.predict(one)[0]))
contributions = explainer.shap_values(one)[0]
print("baseline", round(float(explainer.expected_value), 1))
ordered = sorted(zip(test_e.columns, contributions),
                 key=lambda pair: -abs(pair[1]))
for name, value in ordered:
    print(name, round(float(value), 1))


# Practice and Review

noise = np.random.default_rng(0).normal(size=(len(X), 10))
noise = pd.DataFrame(noise, index=X.index).add_prefix("noise_")
noisy = pd.concat([X, noise], axis=1)
nested_noisy = -cross_val_score(search, noisy, y,
                                cv=KFold(5, shuffle=True, random_state=1),
                                scoring="neg_mean_absolute_error")
print([round(float(s), 1) for s in nested_noisy])
print(round(nested_noisy.mean(), 1))

cheap = int(np.argmin(final.predict(test_e)))
one = test_e.iloc[[cheap]]
print(X_test.iloc[[cheap]].to_string(index=False))
print("actual:", int(y_test.iloc[cheap]),
      " predicted:", int(final.predict(one)[0]))
contributions = explainer.shap_values(one)[0]
ordered = sorted(zip(test_e.columns, contributions),
                 key=lambda pair: -abs(pair[1]))
for name, value in ordered:
    print(name, round(float(value), 1))
