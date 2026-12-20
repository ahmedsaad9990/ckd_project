# Second-dataset test (requirement 6.3)

The application was tested on a dataset it was never developed against: the Kaggle/Seaborn
Titanic training table (`data/titanic.csv`), 891 passengers with mixed numeric and text
columns, missing ages and a 77 % empty `Cabin` column.

## What the app did automatically

- Loaded the file and found **891 rows x 12 columns** (6 numeric, 4 categorical).
- Detected the target column automatically: **Survived** (classification).
- Set aside 2 identifier-like columns (PassengerId, Name) so they never reach a model.
- Applied the same learning-free cleaning as on the CKD data:
  - Sentinel strings -> NaN: 0 cells
  - Whitespace normalisation: 2 cells
  - Category case normalisation: 889 cells
  - Type conversion: none
  - Duplicate rows: 0 rows
- Kept 9 usable features: Pclass, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked.
- Missing values stayed in the training rows and were imputed inside each fold (691 empty cells in the training block).

## Results (5-fold CV on the training rows, then one pass on the test set)

| model               |   f1_macro_mean |   f1_macro_std |   accuracy_mean |   roc_auc_mean |
|:--------------------|----------------:|---------------:|----------------:|---------------:|
| Random Forest       |          0.8146 |         0.0328 |          0.8301 |         0.8851 |
| Decision Tree       |          0.8017 |         0.0281 |          0.8161 |         0.7965 |
| Logistic Regression |          0.8001 |         0.0299 |          0.8118 |         0.8785 |

| model               |   accuracy |   precision_macro |   recall_macro |   f1_macro |   f1_weighted |   roc_auc |
|:--------------------|-----------:|------------------:|---------------:|-----------:|--------------:|----------:|
| Logistic Regression |     0.8268 |            0.822  |         0.8078 |     0.8134 |        0.8249 |    0.8559 |
| Random Forest       |     0.8045 |            0.8074 |         0.7734 |     0.7833 |        0.7988 |    0.8449 |
| Decision Tree       |     0.7821 |            0.7742 |         0.7579 |     0.7637 |        0.7788 |    0.7579 |

Best model: **Random Forest**, test accuracy 0.8045, macro F1 0.7833.

## What needed a human decision

- `Name` and `Ticket` are near-unique text columns; the app classifies them as identifier-like and
  excludes them from modelling, which is the right default but would need a text feature if names mattered.
- `Cabin` is 77 % empty. The app reports it in the quality table; dropping or keeping it is left to the
  user (the cleaning page has a 'drop columns missing more than x %' control).
- `Age` is missing for 20 % of passengers, which the pipeline imputes with the fold median.

## Verdict

No code changes were needed to run on this dataset: the same modules, the same pages and the same
pipeline produced a working analysis. The numbers are lower than on the CKD data, which is expected -
survival is genuinely harder to predict than a near-separable clinical diagnosis.