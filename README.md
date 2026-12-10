# Climate Risk and Health Prediction

Predict whether a record is **climate-sensitive** (1) or not (0) from age, gender, zone, place, date and weather. This is a binary classification project built with scikit-learn pipelines.


## What is inside

|File                                               |What it is                                           |
|---------------------------------------------------|-----------------------------------------------------|
|`Climate_Risk_Health_Prediction_SIMPLE.ipynb`      |The notebook (simple code, comments on every step)   |
|`Climate_Risk_Health_Prediction_Project_Report.txt`|Full write-up: problem, data, method, results, limits|
|`requirements.txt`                                 |Libraries to install                                 |
|`Train (1).csv`                                    |The dataset                  |
|`climate_best_model.joblib`                        |The saved model )     |

## The data

- 3,146 rows, 13 columns, no missing values, no duplicates
- Dates from 2007 to 2022, mostly Iganga and Mayuge districts in Uganda
- Columns: `zone`, `gender`, `deathdate`, `age`, `avg_temperature`, `max_temperature`, `min_temperature`, `precipitation`, `latitude`, `longitude`, `location`, and the target `is_climate_sensitive`
- About 65% of records are 1 and 35% are 0

## Requirements

- Python 3.9 or newer
- Libraries (see `requirements.txt`): pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, notebook

## How to run

**Option A: Google Colab (easiest)**

1. Upload the notebook to Colab (File > Upload notebook).
1. Upload `Train (1).csv` using the folder icon on the left.
1. Run all cells (Runtime > Run all). Colab already has all the libraries.

**Option B: on your computer**

```
pip install -r requirements.txt
jupyter notebook
```

Open the notebook, set `DATA_PATH` in Step 1 to where your CSV is, then run all cells.

## What the notebook does

1. Load the data
1. Clean it (missing values, duplicates, date type)
1. Look at it with charts (EDA)
1. Make new columns: year, month, rainy season, temperature range, age groups, district
1. Split into 80% train and 20% test
1. Build pipelines (fill empty values, scale numbers, one-hot encode text, model)
1. Compare 3 algorithms with 5-fold cross-validation, plus a dummy baseline
1. Tune each algorithm with `GridSearchCV`
1. Test on the hidden 20%
1. Check which columns matter (permutation importance)
1. Save the best model

Algorithms compared: **Logistic Regression**, **Random Forest**, **Gradient Boosting** (`HistGradientBoostingClassifier`).

## Results (test set, 630 rows)

|Model              |Accuracy|F1   |ROC-AUC|
|-------------------|--------|-----|-------|
|Logistic Regression|0.771   |0.836|0.832  |
|Random Forest      |0.735   |0.808|0.823  |
|Gradient Boosting  |0.752   |0.820|0.838  |

- The three models are close. The gaps are small for a test set of this size.
- Random Forest overfits (train AUC 0.93 vs test 0.82).
- Age matters most, then the year. Weather adds very little.

## Use the saved model

```python
import joblib
model = joblib.load("climate_best_model.joblib")
model.predict(new_data)   # new_data needs the same columns as X in the notebook
```

## Limitations

- The label is not documented
- Small dataset
- Age and year are mixed together
- Random split, not a split by time
- One district makes up about 74% of the data

