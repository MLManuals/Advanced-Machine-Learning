"""Chapter 1: Welcome to Advanced Machine Learning -- code from the book, run top to bottom."""


# What Makes a Model ``Advanced''
import pandas as pd

deliveries = pd.DataFrame({
    "packages": [2, 4, 1, 5, 2, 8],
    "distance_km": [10, 8, 15, 10, 20, 8]})
deliveries["minutes"] = [20, 11, 50, 11, 35, 8]

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

raw = deliveries[["packages", "distance_km"]]
raw_model = LinearRegression().fit(raw, deliveries["minutes"])
raw_guess = raw_model.predict(raw)
print(raw_guess.round(1))
print(round(mean_absolute_error(deliveries["minutes"], raw_guess), 2))

deliveries["km_per_package"] = deliveries["distance_km"] / deliveries["packages"]
ratio = deliveries[["km_per_package"]]
ratio_model = LinearRegression().fit(ratio, deliveries["minutes"])
ratio_guess = ratio_model.predict(ratio)
print(ratio_guess.round(1))
print(round(mean_absolute_error(deliveries["minutes"], ratio_guess), 2))
