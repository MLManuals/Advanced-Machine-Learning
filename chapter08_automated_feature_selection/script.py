"""Chapter 8: Automated Feature Selection -- the code from the book, run top to bottom."""


# Why Fewer Features Can Be Better

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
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
numbers = ["age", "frame", "gears", "condition"]

def model():
    return LGBMRegressor(n_estimators=400, learning_rate=0.05,
                         random_state=0, verbose=-1)

rng = np.random.default_rng(3)
full = bikes[numbers].copy()
for i in range(1, 24):
    full[f"junk{i}"] = rng.normal(0, 1, n)
y = bikes["price"]
F_train, F_val, y_train, y_val = train_test_split(full, y, test_size=0.25,
                                                  random_state=0)

few = model().fit(F_train[numbers], y_train)
many = model().fit(F_train, y_train)
print(round(mean_absolute_error(y_val, few.predict(F_val[numbers]))),
      round(mean_absolute_error(y_val, many.predict(F_val))))  # 85 86

small = bikes.sample(300, random_state=0).reset_index(drop=True)
rng = np.random.default_rng(8)
noise = {f"x{i}": rng.normal(0, 1, len(small)) for i in range(1, 201)}
S = pd.concat([small[numbers], pd.DataFrame(noise)], axis=1)
price = small["price"]
folds = KFold(5, shuffle=True, random_state=0)

def cv_error(columns):
    scored = cross_val_score(model(), S[columns], price, cv=folds,
                             scoring="neg_mean_absolute_error")
    return round(-scored.mean())

print(cv_error(numbers), cv_error(list(S.columns)))  # 90 97

chance = S.drop(columns=numbers).corrwith(price).abs()
print(round(chance.max(), 2), (chance > 0.1).sum())  # 0.15 18


# Recursive Feature Elimination

counted = model().fit(S, price)
ranked = pd.Series(counted.feature_importances_, index=S.columns)
print(ranked.sort_values(ascending=False).head(6).to_string())

def gain_model():
    return LGBMRegressor(n_estimators=400, learning_rate=0.05, random_state=0,
                         verbose=-1, importance_type="gain")

gained = gain_model().fit(S, price)
ranked = pd.Series(gained.feature_importances_, index=S.columns)
print(ranked.sort_values(ascending=False).head(6).round().to_string())

from sklearn.feature_selection import RFE

keeper = RFE(gain_model(), n_features_to_select=5, step=20).fit(S, price)
kept = list(S.columns[keeper.support_])
print(kept, cv_error(kept))


# Permutation Importance Revisited

from sklearn.inspection import permutation_importance

S_train, S_val, p_train, p_val = train_test_split(S, price, test_size=0.3,
                                                  random_state=0)
fitted = model().fit(S_train, p_train)
shuffled = permutation_importance(fitted, S_val, p_val, n_repeats=10,
                                  random_state=0,
                                  scoring="neg_mean_absolute_error")
scores = pd.Series(shuffled.importances_mean, index=S.columns)
print(scores.sort_values(ascending=False).head(6).round(1).to_string())

best_five = list(scores.sort_values(ascending=False).head(5).index)
print(cv_error(best_five))  # 93


# A First Look at SHAP Values

# %pip install shap  # run this line in a notebook

import shap

explainer = shap.TreeExplainer(model().fit(S, price))
values = explainer.shap_values(S)
print(values.shape)  # (300, 204)

one = pd.Series(values[28], index=S.columns)
here = model().fit(S, price).predict(S.iloc[[28]])[0]
print(round(explainer.expected_value, 1), round(here, 1))
print(one[numbers].round(1).to_string())
print(round(one.drop(numbers).sum(), 1))

strength = pd.Series(np.abs(values).mean(axis=0), index=S.columns)
print(strength.sort_values(ascending=False).head(6).round(1).to_string())


# Choosing Features You Can Defend

from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor

rng = np.random.default_rng(1)
nothing = pd.DataFrame(rng.normal(0, 1, (100, 2000)),
                       columns=[f"v{i}" for i in range(2000)])
unrelated = pd.Series(rng.normal(500, 100, 100))

def noise_error(estimator, columns):
    scored = cross_val_score(estimator, columns, unrelated, cv=folds,
                             scoring="neg_mean_absolute_error")
    return round(-scored.mean())

print(noise_error(DummyRegressor(), nothing))  # 87

looks = nothing.corrwith(unrelated).abs().sort_values(ascending=False)
print(round(looks.max(), 2))
chosen_early = list(looks.head(10).index)
print(noise_error(LinearRegression(), nothing[chosen_early]))
inside = make_pipeline(SelectKBest(f_regression, k=10), LinearRegression())
print(noise_error(inside, nothing))


# Practice and Review

for width in [10, 50, 500]:
    rng = np.random.default_rng(8)
    noise = {f"x{i}": rng.normal(0, 1, len(small)) for i in range(1, width + 1)}
    T = pd.concat([small[numbers], pd.DataFrame(noise)], axis=1)
    scored = cross_val_score(model(), T, price, cv=folds,
                             scoring="neg_mean_absolute_error")
    print(width, round(-scored.mean(), 1))

big = bikes.sample(2000, random_state=0).reset_index(drop=True)
rng = np.random.default_rng(8)
noise = {f"x{i}": rng.normal(0, 1, len(big)) for i in range(1, 201)}
B = pd.concat([big[numbers], pd.DataFrame(noise)], axis=1)
B_train, B_val, b_train, b_val = train_test_split(B, big["price"],
                                                  test_size=0.3, random_state=0)
result = permutation_importance(model().fit(B_train, b_train), B_val, b_val,
                                n_repeats=10, random_state=0,
                                scoring="neg_mean_absolute_error")
found = pd.Series(result.importances_mean, index=B.columns)
found = found.sort_values(ascending=False)
print(found.head(4).round(1).to_string())
print(list(found.index).index("frame") + 1, round(found["frame"], 1))

for seed in [1, 2, 3]:
    S_train, S_val, p_train, p_val = train_test_split(S, price, test_size=0.3,
                                                      random_state=seed)
    result = permutation_importance(model().fit(S_train, p_train), S_val, p_val,
                                    n_repeats=10, random_state=0,
                                    scoring="neg_mean_absolute_error")
    top = pd.Series(result.importances_mean, index=S.columns)
    print(seed, list(top.sort_values(ascending=False).head(5).index))
