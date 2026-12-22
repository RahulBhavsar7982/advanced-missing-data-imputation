# Advanced Missing Data Imputation in Scikit-Learn

Three Jupyter notebooks that go beyond mean/median filling: **random sample imputation**, **missing indicators**, and **tuning the imputer as a hyperparameter** with `GridSearchCV`. Built on the Titanic dataset (plus Ames Housing for categorical data).

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

## Notebooks

| Notebook | What it shows |
| -------- | ------------- |
| `random-sample-imputation.ipynb` | Fill missing values with random values drawn from the training data, for numeric (`Age`) and categorical (`GarageQual`, `FireplaceQu`) columns |
| `missing-indicator.ipynb` | Add a True/False column that marks which rows were missing, using `MissingIndicator` and `SimpleImputer(add_indicator=True)` |
| `automatically-select-imputer-parameters.ipynb` | Put imputers inside a `Pipeline` and let `GridSearchCV` pick the best imputation strategy together with the model settings |

## Results

| Experiment | Result |
| ---------- | ------ |
| Random sample imputation: variance of `Age` | 204.35 before, **208.33** after (spread is preserved) |
| Random sample imputation: covariance of `Fare` with `Age` | 71.51 before, **43.00** after (relationship weakens) |
| Random sample imputation: `GarageQual` category shares | Almost unchanged (`TA` 95.1% to 94.9%) |
| Logistic Regression with mean imputation only | 0.615 test accuracy |
| Logistic Regression with mean imputation + missing indicator | **0.631** test accuracy |
| Tuned pipeline (`GridSearchCV`, 10-fold) | Best: mean for numbers, most frequent for categories, `C=1.0`, CV accuracy **0.788** |

## Key Takeaways

- **Random sample imputation** keeps the distribution and variance of a column, unlike mean/median, but it **weakens the relationship** with other columns because the filled values ignore them.
- A **missing indicator** keeps the fact that a value was missing, which can carry information. Here the accuracy rose from 0.615 to 0.631 on a test set of 179 rows, which is only a few predictions, so treat it as a hint and not as proof.
- **Imputation choices are hyperparameters.** Putting them in a `Pipeline` lets cross-validation choose them, and it also keeps the test data out of every fitted step.
- Always take the values for imputation from the **training set only**.

## Getting Started

```bash
git clone https://github.com/RahulBhavsar7982/<your-repo-name>.git
cd <your-repo-name>
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Download `train.csv` (Titanic) and the house-prices `train.csv` from Kaggle and place them next to the notebooks. In the random sample notebook the housing file is read as `house-train.csv`.

## Example

```python
from sklearn.impute import SimpleImputer

# Mean imputation + an extra True/False column for rows that were missing
imputer = SimpleImputer(strategy='mean', add_indicator=True)
X_train_t = imputer.fit_transform(X_train)
X_test_t = imputer.transform(X_test)
```

## Author

**Rahul Bhavsar**
B.Sc. Computer Science student | Aspiring Data Scientist
GitHub: [@RahulBhavsar7982](https://github.com/RahulBhavsar7982)
