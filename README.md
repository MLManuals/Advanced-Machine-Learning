# Advanced Machine Learning -- Code Companion

This repository holds the code for every chapter of *Advanced Machine Learning*, the fifth book in the [ML Manuals](https://github.com/MLManuals) series: the book that picks up where *Machine Learning* left off and teaches the methods companies actually rely on, every idea explained in plain English before a line of code.

Each chapter gets its own folder with a runnable Jupyter notebook and an equivalent plain Python script, so you can follow along in Colab, in Jupyter, or from the command line.

## Chapters

| # | Chapter | Open in Colab |
|---|---|---|
| 1 | [Welcome to Advanced Machine Learning](chapter01_welcome_to_advanced_machine_learning/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter01_welcome_to_advanced_machine_learning/notebook.ipynb) |
| 2 | [Feature Engineering That Actually Works](chapter02_feature_engineering_that_actually_works/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter02_feature_engineering_that_actually_works/notebook.ipynb) |
| 3 | [Gradient Boosting From the Ground Up](chapter03_gradient_boosting_from_the_ground_up/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter03_gradient_boosting_from_the_ground_up/notebook.ipynb) |
| 4 | [XGBoost in Practice](chapter04_xgboost_in_practice/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter04_xgboost_in_practice/notebook.ipynb) |
| 5 | [LightGBM and CatBoost](chapter05_lightgbm_and_catboost/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter05_lightgbm_and_catboost/notebook.ipynb) |
| 6 | [Choosing Between Boosted Models](chapter06_choosing_between_boosted_models/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter06_choosing_between_boosted_models/notebook.ipynb) |
| 7 | [Encoding Categories the Smart Way](chapter07_encoding_categories_the_smart_way/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter07_encoding_categories_the_smart_way/notebook.ipynb) |
| 8 | [Automated Feature Selection](chapter08_automated_feature_selection/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter08_automated_feature_selection/notebook.ipynb) |
| 9 | [Opening the Black Box with SHAP](chapter09_opening_the_black_box_with_shap/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter09_opening_the_black_box_with_shap/notebook.ipynb) |
| 10 | [Partial Dependence and Global Explanations](chapter10_partial_dependence_and_global_explanations/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter10_partial_dependence_and_global_explanations/notebook.ipynb) |
| 11 | [Stacking Models Together](chapter11_stacking_models_together/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter11_stacking_models_together/notebook.ipynb) |
| 12 | [Nested Cross Validation](chapter12_nested_cross_validation/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter12_nested_cross_validation/notebook.ipynb) |
| 13 | [Time Series Data and Honest Validation](chapter13_time_series_data_and_honest_validation/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter13_time_series_data_and_honest_validation/notebook.ipynb) |
| 14 | [Forecasting in Practice](chapter14_forecasting_in_practice/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter14_forecasting_in_practice/notebook.ipynb) |
| 15 | [Your Advanced Machine Learning Project](chapter15_your_advanced_machine_learning_project/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Advanced-Machine-Learning/blob/main/chapter15_your_advanced_machine_learning_project/notebook.ipynb) |

## What's in each folder

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book. Open the Colab badge above and it runs with nothing to install.
- `script.py` -- the same code as a plain Python script, with a comment for each section, in case you would rather run it from the command line.

## Running locally instead of Colab

```
git clone https://github.com/MLManuals/Advanced-Machine-Learning.git
cd Advanced-Machine-Learning
pip install -r requirements.txt
jupyter notebook
```

## Regenerating the data

Every dataset in *Advanced Machine Learning* is generated in code with a fixed random seed, right there in the chapter that introduces it: the used laptops of the boosting chapters, the second hand bicycles for encoding, the credit card applicants for SHAP, the home electricity bills for stacking, the daily bakery sales for forecasting, and the second hand phones of the capstone. There is no separate data file to regenerate -- running a chapter's own setup cells rebuilds its data exactly, every time.

Several chapters build directly on an earlier chapter's data or fitted model, exactly as the book does when it says "run that chapter's cells first." Where that happens, the chapter's notebook and script include a short setup section at the top, copied from the earlier chapter, so every notebook here still runs on its own from top to bottom.

## About the book

*Advanced Machine Learning* assumes everything in *Machine Learning* and goes further: gradient boosting built from the ground up, then XGBoost, LightGBM and CatBoost; deep feature engineering and smart encoding; SHAP and partial dependence for explaining a model; stacking and nested cross validation for combining and judging models honestly; and time series forecasting. It closes with a full capstone project. It is the fifth book in the ML Manuals series, after *Python for Machine Learning*, *Data Analysis with Python*, *Mathematics for Machine Learning*, and *Machine Learning*, and it is followed by *Deep Learning*.
