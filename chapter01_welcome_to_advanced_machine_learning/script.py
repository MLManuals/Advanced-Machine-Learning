"""Chapter 1: Welcome to Advanced Machine Learning -- the code from the book, run top to bottom."""


# What Makes a Model “Advanced”

import pandas as pd

deliveries = pd.DataFrame({
    "packages": [2, 4, 1, 5, 2, 8],
    "distance_km": [10, 8, 15, 10, 20, 8],
    "minutes": [20, 11, 50, 11, 35, 8]})

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

raw = deliveries[["packages", "distance_km"]]
raw_model = LinearRegression().fit(raw, deliveries["minutes"])
raw_guess = raw_model.predict(raw)
print(raw_guess.round(1))  # [24.7 15.  36.3 15.2 41.5  2.3]
print(round(mean_absolute_error(deliveries["minutes"], raw_guess), 2))  # 6.47

deliveries["km_per_package"] = deliveries["distance_km"] / deliveries["packages"]
ratio = deliveries[["km_per_package"]]
ratio_model = LinearRegression().fit(ratio, deliveries["minutes"])
ratio_guess = ratio_model.predict(ratio)
print(ratio_guess.round(1))  # [20. 11. 50. 11. 35.  8.]
print(round(mean_absolute_error(deliveries["minutes"], ratio_guess), 2))  # 0.0


# Practice and Review

deliveries.loc[6] = [3, 30, 35, 0]
deliveries["km_per_package"] = deliveries["distance_km"] / deliveries["packages"]
ratio = deliveries[["km_per_package"]]
ratio_model = LinearRegression().fit(ratio, deliveries["minutes"])
ratio_guess = ratio_model.predict(ratio)
print(round(mean_absolute_error(deliveries["minutes"], ratio_guess), 2))  # 0.0

trip = pd.DataFrame({"packages": [0], "distance_km": [20]})
print(trip["distance_km"] / trip["packages"])
