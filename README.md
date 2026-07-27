# PGCB Demand Forecasting with MLflow

## Overview
This project builds a machine learning pipeline to forecast electricity demand using PGCB demand data. The workflow includes data preparation, feature engineering, training multiple regression models, tracking experiments with MLflow, selecting the best model, registering it, promoting it to production, and serving it through a REST API.

## Objective
The main goal of this project is to predict electricity demand accurately and demonstrate an end-to-end MLOps workflow using MLflow.

## Dataset
The dataset contains historical power demand data and related input features used to train regression models for demand forecasting.

## Project Files
- `01_load_data.py` – loads the dataset
- `02_eda.py` – performs exploratory data analysis
- `03_feature_engineering.py` – creates input features
- `04_train_test_split.py` – prepares training and test sets
- `05_train_models.py` – trains and logs models to MLflow
- `promote_best_model.py` – promotes the best registered model to production
- `test_input.json` – sample input for API testing

## Models Trained
The following models were trained and tracked in MLflow:
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

A stacking ensemble was also attempted as an advanced extension, but it was not included in the final production comparison because of MLflow logging issues with the composite model.

## Results
| Model | MAE | RMSE |
|------|------|------|
| Random Forest | 102.58 | 299.73 |
| Gradient Boosting | 172.08 | 602.48 |
| XGBoost | 236.94 | 797.22 |

## Best Model
Random Forest was selected as the best model because it achieved the lowest MAE and RMSE among the successfully tracked models.

## MLflow Experiment Tracking
MLflow was used to:
- track model runs
- log parameters
- log evaluation metrics
- store model artifacts
- compare models in the UI

## Model Registry
The selected best model was registered in MLflow Model Registry as:

`pgcb_demand_model`

The final production version was promoted with the alias:

`@production`

## Model Serving
The promoted model was served locally using MLflow:

```powershell
mlflow models serve -m "models:/pgcb_demand_model@production" -p 1234 --no-conda
```

The deployed model was tested with:

```powershell
curl.exe -X POST http://127.0.0.1:1234/invocations -H "Content-Type: application/json" -d "@test_input.json"
```

Example prediction output:

```json
{"predictions": [8104.353681651695]}
```

## How to Run
1. Activate the virtual environment
2. Run the training script:
   ```powershell
   python 05_train_models.py
   ```
3. Start the MLflow UI:
   ```powershell
   mlflow ui
   ```
4. Promote the best model:
   ```powershell
   python promote_best_model.py
   ```
5. Serve the production model:
   ```powershell
   mlflow models serve -m "models:/pgcb_demand_model@production" -p 1234 --no-conda
   ```

## Conclusion
This project demonstrates an end-to-end machine learning workflow for electricity demand forecasting with experiment tracking, model comparison, model registry, promotion, and serving using MLflow.