# House Sales in King County, USA — Price Prediction

Regression analysis to estimate the sale price of houses in King County (Seattle area, WA) from features such as living area, bedrooms, floors, view and grade. Final project of the IBM Data Analysis with Python course (Coursera).

## Dataset
House sales between **May 2014 and May 2015** (`kc_house_data_NaN.csv`, ~21.6k rows, from the IBM course storage; original dataset on [Kaggle](https://www.kaggle.com/harlfoxem/housesalesprediction)). The notebook downloads it automatically.

## What the notebook does
1. **Import and inspect** the data (`dtypes`, summary statistics).
2. **Wrangling**: drop `id`/`Unnamed: 0`, fill missing `bedrooms` and `bathrooms` with the mean.
3. **EDA**: floor counts, waterfront effect on price (boxplot), correlation of features with `price`, regression plots.
4. **Models** (scikit-learn): simple and multiple linear regression, a `Pipeline` (scaling + polynomial features + linear regression), and Ridge regression with polynomial features.

## Results (R²)
| Model | Data | R² |
|---|---|---|
| Linear regression, `long` only | train | 0.0005 |
| Linear regression, `sqft_living` only | train | 0.493 |
| Linear regression, 11 selected features | train | 0.658 |
| Pipeline (scaler + polynomial + linear) | train | 0.751 |
| Ridge (alpha=0.1), 11 features | test (15%) | 0.648 |
| Ridge (alpha=0.1) + polynomial degree 2 | test (15%) | **0.700** |

Living area is the strongest single predictor, and combining features and polynomial terms gives a clear gain. The pipeline score is measured on the training data, so the test-set values are the fairer comparison.

## How to run
```bash
git clone https://github.com/FelixDominguezz/house-sales-king-county.git
cd house-sales-king-county
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/house_sales_king_county.ipynb
```
The notebook was written for JupyterLite (it uses `piplite` and `pyodide` in the first cells). To run it locally, comment out or remove those lines, since the packages come from `requirements.txt`.

## Stack
Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn
