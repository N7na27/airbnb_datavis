# Hyperparameter search log (Random Forest)

Each search was a GridSearchCV with 3-fold CV on the training set, scored by RMSE of log(price) (lower is better).
These runs are documented here for the report; `final_project.py` only uses the final best values.

## Search 1: wide sweep of tree depth and features per split
Grid: n_estimators=[100], max_depth=[10, 20, None], max_features=["sqrt", 0.3, 1.0]
Takeaway: deeper trees are much better (depth 10 underfits badly), and using ~30% of features per split beats both sqrt and all features.

```
param_model__max_depth param_model__max_features  param_model__n_estimators     rmse
                  None                       0.3                        100 0.348120
                    20                       0.3                        100 0.350577
                  None                      sqrt                        100 0.352186
                  None                       1.0                        100 0.356465
                    20                       1.0                        100 0.357813
                    20                      sqrt                        100 0.372102
                    10                       1.0                        100 0.390825
                    10                       0.3                        100 0.392260
                    10                      sqrt                        100 0.441132
BEST {'model__max_depth': None, 'model__max_features': 0.3, 'model__n_estimators': 100} 0.34811992050523327
```

## Search 2: refine around depth=None / max_features=0.3, add min_samples_leaf
Grid: n_estimators=[100], max_depth=[30, None], max_features=[0.2, 0.3, 0.4], min_samples_leaf=[1, 2, 4]
Takeaway: min_samples_leaf=1 is clearly best. Depth 30 vs None makes no difference. max_features from 0.2 to 0.4 is nearly flat.

```
param_model__max_depth  param_model__max_features  param_model__min_samples_leaf  param_model__n_estimators     rmse
                  None                        0.4                              1                        100 0.348049
                  None                        0.3                              1                        100 0.348120
                    30                        0.2                              1                        100 0.348130
                    30                        0.3                              1                        100 0.348153
                  None                        0.2                              1                        100 0.348165
                    30                        0.4                              1                        100 0.348764
                    30                        0.4                              2                        100 0.350312
                  None                        0.4                              2                        100 0.350803
                  None                        0.3                              2                        100 0.350863
                    30                        0.3                              2                        100 0.350915
                    30                        0.2                              2                        100 0.352755
                  None                        0.2                              2                        100 0.352785
                    30                        0.4                              4                        100 0.357105
                  None                        0.4                              4                        100 0.357464
                    30                        0.3                              4                        100 0.358690
                  None                        0.3                              4                        100 0.358727
                    30                        0.2                              4                        100 0.362427
                  None                        0.2                              4                        100 0.362479
BEST {'model__max_depth': None, 'model__max_features': 0.4, 'model__min_samples_leaf': 1, 'model__n_estimators': 100} 0.34804894882777476
```

## Search 3: fix depth/leaf, refine max_features, try more trees
Grid: n_estimators=[100, 200, 300], max_depth=[None], max_features=[0.3, 0.4, 0.5], min_samples_leaf=[1]
Takeaway: more trees help a little (0.348 -> 0.346). Best: 300 trees, max_features=0.3.

```
param_model__max_depth  param_model__max_features  param_model__min_samples_leaf  param_model__n_estimators     rmse
                  None                        0.3                              1                        300 0.346439
                  None                        0.4                              1                        300 0.346842
                  None                        0.3                              1                        200 0.346966
                  None                        0.4                              1                        200 0.347371
                  None                        0.5                              1                        300 0.347545
                  None                        0.4                              1                        100 0.348049
                  None                        0.5                              1                        200 0.348110
                  None                        0.3                              1                        100 0.348120
                  None                        0.5                              1                        100 0.349142
BEST {'model__max_depth': None, 'model__max_features': 0.3, 'model__min_samples_leaf': 1, 'model__n_estimators': 300} 0.3464394567633578
```
