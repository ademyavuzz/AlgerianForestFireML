# Algerian Forest Fire ML

Two paired machine learning studies on the Algerian Forest Fires dataset, sharing the same cleaning and feature selection pipeline but answering different questions:

| Notebook | Task | Target | Best result |
| :-- | :-- | :-- | :-- |
| `AlgerianForestFireClassification.ipynb` | Binary classification | `Classes`, fire or no fire | Accuracy 0.967, ROC AUC 0.998 |
| `AlgerianForestFireRegression.ipynb` | Regression | `FWI`, Fire Weather Index | R2 score 0.984 |

## Dataset

244 daily observations from two regions of Algeria, collected between June and September 2012. Each record combines meteorological readings with the components of the Canadian Fire Weather Index system.

| Group | Columns |
| :-- | :-- |
| Date | `day`, `month`, `year` |
| Weather | `Temperature`, `RH` relative humidity, `Ws` wind speed, `Rain` |
| FWI system | `FFMC`, `DMC`, `DC`, `ISI`, `BUI`, `FWI` |
| Label | `Classes`, fire or not fire |

## Preprocessing

Both notebooks apply the same preparation:

1. Drop four malformed rows that carry the region header inside the data body rather than valid observations.
2. Cast the FWI component columns to float, since they load as object type because of trailing whitespace in the source file.
3. Map the `Classes` label to a binary target with `not fire` as 0 and `fire` as 1.
4. Split into training and test sets at 75/25 with a fixed random state.
5. Remove multicollinear features. A helper walks the correlation matrix of the training split and drops any column whose absolute correlation with an earlier column exceeds the threshold. The threshold is computed on the training split only, then the same columns are dropped from the test split so no test information leaks into feature selection.

The FWI system components are correlated by construction, which is why this step matters here rather than being a routine precaution.

## Classification study

Logistic regression, evaluated at three levels of tuning.

| Stage | Accuracy | Notes |
| :-- | :-- | :-- |
| Baseline | 0.951 | Default logistic regression |
| GridSearchCV | 0.967 | Cross validated best score 0.978 |
| RandomizedSearchCV | 0.967 | 100 iterations, matched grid search at a fraction of the cost |

The search space covers the penalty type (`l1`, `l2`, `elasticnet`), the regularization strength `C` across five orders of magnitude, six solvers, and sixteen class weight combinations, cross validated with stratified k fold.

The tuned model reaches a ROC AUC of 0.998. A `LazyClassifier` sweep across 32 algorithms is included as a comparison baseline. Results are read alongside the confusion matrix rather than accuracy alone, since the class balance is not even.

## Regression study

Predicting the Fire Weather Index from the remaining features, comparing linear models with and without built in cross validated regularization.

| Model | R2 | MAE | MSE |
| :-- | :-- | :-- | :-- |
| Linear Regression | 0.984 | 0.580 | 0.718 |
| Ridge | 0.983 | 0.599 | 0.745 |
| RidgeCV | 0.983 | 0.599 | 0.745 |
| LassoCV | 0.982 | 0.633 | 0.812 |
| ElasticNetCV | 0.980 | 0.673 | 0.865 |
| Lasso | 0.949 | 1.133 | 2.248 |
| ElasticNet | 0.876 | 1.856 | 5.487 |

The plain Lasso and ElasticNet fits use a default alpha that regularizes too aggressively for this dataset. Their cross validated counterparts recover almost all of the lost fit, which is the practical point of the comparison. A `LazyRegressor` sweep across 42 algorithms is included for reference.

## Running

```bash
pip install pandas numpy matplotlib seaborn scikit-learn lazypredict
jupyter notebook
```

Open either notebook and run all cells. The dataset is included in the repository.

## Tech stack

Python, pandas, NumPy, scikit-learn, seaborn, matplotlib, lazypredict.

## Author

Adem Yavuz
