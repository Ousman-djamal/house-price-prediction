# House Price Prediction – Ames Housing Dataset

## 1. Project Overview

This project predicts residential house sale prices using supervised machine learning regression.

The workflow covers data inspection, missing-value treatment, numerical and categorical preprocessing, model training, and evaluation.

Three regression models are compared:
- Linear Regression
- Ridge Regression
- Lasso Regression

The notebook was developed in Google Colab using Python and Scikit-learn.

## 2. Dataset

The project uses the Ames Housing dataset (`AmesHousing.csv`).

Initial dataset dimensions:
- **2,930 observations**
- **82 columns**
- Target variable: `SalePrice`

The original data contains numerical and categorical information describing each property.

> The dataset CSV is not included in this repository. Obtain the Ames Housing CSV separately and upload it when running the notebook.

## 3. Workflow

### 3.1. Loading and initial preparation

The CSV is loaded with Pandas. The identifier columns `Order` and `PID` are removed because they are not used as predictive house characteristics.

The target and explanatory variables are separated:
- `X`: explanatory variables
- `y`: `SalePrice`

After removing the two identifiers, `X` contains **79 features**.

### 3.2. Feature types

The notebook identifies:
- **36 numerical features**
- **43 categorical features**

Different preprocessing operations are applied depending on the feature type and the meaning of missing values.

### 3.3. Train-test split

The data is split with `train_test_split`:
- Training set: 80% — **2,344 rows**
- Testing set: 20% — **586 rows**
- `random_state=42`

### 3.4. Missing-value treatment

A key part of this project is distinguishing between a genuinely unknown value and a missing value that represents the absence of an item or facility.

**Categorical columns where a missing value represents absence** are filled with `"None"`:
- `Alley`
- `Mas Vnr Type`
- `Bsmt Qual`
- `Bsmt Cond`
- `Bsmt Exposure`
- `BsmtFin Type 1`
- `BsmtFin Type 2`
- `Fireplace Qu`
- `Pool QC`
- `Fence`
- `Misc Feature`

**Numerical columns where a missing value represents absence** are filled with `0`:
- `Mas Vnr Area`
- `BsmtFin SF 1`
- `BsmtFin SF 2`
- `Bsmt Unf SF`
- `Total Bsmt SF`
- `Bsmt Full Bath`
- `Bsmt Half Bath`

**Garage-specific treatment**

The notebook identifies houses without a garage using missing values in `Garage Type`.
For those houses:
- `Garage Finish`, `Garage Qual`, and `Garage Cond` are set to `"None"`.
- `Garage Yr Blt`, `Garage Cars`, and `Garage Area` are set to `0`.
- `Garage Type` is set to `"None"`.

**Other features**
- Remaining numerical features: median imputation.
- Remaining categorical features: most-frequent-value imputation.

### 3.5. Preprocessing

The preprocessing is organized with Scikit-learn pipelines and a `ColumnTransformer`.

Numerical features:
- `SimpleImputer(strategy="median")`
- `StandardScaler()`

Numerical features representing absent equipment:
- `SimpleImputer(strategy="constant", fill_value=0)`
- `StandardScaler()`

Categorical features representing absent equipment:
- `SimpleImputer(strategy="constant", fill_value="None")`
- `OneHotEncoder(handle_unknown="ignore")`

Other categorical features:
- `SimpleImputer(strategy="most_frequent")`
- `OneHotEncoder(handle_unknown="ignore")`

### 3.6. Model training

Each model is combined with the preprocessing steps in a complete Scikit-learn `Pipeline`.

| Model | Configuration |
|---|---|
| Linear Regression | `LinearRegression()` |
| Ridge Regression | `Ridge(alpha=1.0)` |
| Lasso Regression | `Lasso(alpha=1.0, max_iter=20000)` |

All three models use the same train-test split and preprocessing design.

### 3.7. Evaluation metrics

The notebook evaluates the models using:
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **R² Test** — coefficient of determination on the test set
- **R² Train** — coefficient of determination on the training set

MAE and RMSE are expressed in the same unit as `SalePrice`. Lower values indicate smaller prediction errors. A higher R² indicates that the model explains more of the target variation on the evaluated data.

## 4. Results

The following results are taken from the notebook execution:

| Model | MAE | RMSE | R² Test | R² Train |
|---|---:|---:|---:|---:|
| Linear Regression | 15,650.39 | 29,032.81 | 0.8949 | 0.9405 |
| Ridge Regression | 16,127.28 | **28,741.94** | **0.8970** | 0.9300 |
| Lasso Regression | **15,631.09** | 28,963.75 | 0.8954 | 0.9405 |

### Interpretation

- **Ridge Regression** has the lowest RMSE and the highest test R² in this comparison.
- **Lasso Regression** has the lowest MAE.
- The three models obtain close test R² scores.
- Ridge has a smaller gap between training and test R² than Linear Regression and Lasso in these results.

The test-set target mean printed by the notebook is approximately **189,651.47**. The notebook also calculates a relative MAE of approximately **8.24%** for the final model evaluated in the loop (Lasso). This percentage is a contextual comparison with the test-set mean, not a universal quality threshold.

## 5. Technologies

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn

## 6. Repository Structure

```text
house-price-prediction/
├── README.md
├── requirements.txt
└── notebooks/
    └── house_price_prediction.ipynb
```

## 7. Run the Notebook

1. Open `notebooks/house_price_prediction.ipynb` in Google Colab.
2. Obtain the Ames Housing CSV dataset.
3. Run the first cell and upload the CSV file.
4. Run the remaining cells in order.
5. Review the model comparison table and evaluation metrics.

## 8. Conclusion

This project compares three linear regression approaches for house-price prediction and demonstrates a structured preprocessing workflow for mixed numerical and categorical data.

In the notebook's results, Ridge achieves the best RMSE and test R², while Lasso achieves the lowest MAE. The comparison illustrates why model evaluation should consider several metrics rather than relying on a single score.
