import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

train = pd.read_csv("data/train.csv", index_col="datetime", parse_dates=True)
test = pd.read_csv("data/test.csv", index_col="datetime", parse_dates=True)
drop_cols = ["demand_mw", "remarks"]
feature_cols = [c for c in train.columns if c not in drop_cols]

X_train = train[feature_cols]
y_train = train["demand_mw"]

X_test = test[feature_cols]
y_test = test["demand_mw"]

mlflow.set_experiment("pgcb-demand-forecast")

with mlflow.start_run(run_name="random_forest_baseline"):
    mlflow.self_tag("mlflow.user","namratha")
    model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5

    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 12)
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.sklearn.log_model(model, "model")

    print("MAE:", mae)
    print("RMSE:", rmse)

with mlflow.start_run(run_name="gradient_boosting"):
    mlflow.self_tag("mlflow.user","namratha")
    gb_model = GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
    gb_model.fit(X_train, y_train)

    gb_preds = gb_model.predict(X_test)
    gb_mae = mean_absolute_error(y_test, gb_preds)
    gb_rmse = mean_squared_error(y_test, gb_preds) ** 0.5

    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 5)
    mlflow.log_param("learning_rate", 0.1)
    mlflow.log_metric("MAE", gb_mae)
    mlflow.log_metric("RMSE", gb_rmse)
    mlflow.sklearn.log_model(gb_model, "model")

    print("Gradient Boosting MAE:", gb_mae)
    print("Gradient Boosting RMSE:", gb_rmse)

with mlflow.start_run(run_name="xgboost"):
    mlflow.self_tag("mlflow.user","namratha")
    xgb_model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train)

    xgb_preds = xgb_model.predict(X_test)
    xgb_mae = mean_absolute_error(y_test, xgb_preds)
    xgb_rmse = mean_squared_error(y_test, xgb_preds) ** 0.5

    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 6)
    mlflow.log_param("learning_rate", 0.1)
    mlflow.log_metric("MAE", xgb_mae)
    mlflow.log_metric("RMSE", xgb_rmse)
    mlflow.xgboost.log_model(xgb_model, "model")

    print("XGBoost MAE:", xgb_mae)
    print("XGBoost RMSE:", xgb_rmse)
    
with mlflow.start_run(run_name="stacking_ensemble"):
    estimators = [
        ("rf", RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)),
        ("gb", GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)),
        ("xgb", XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)),
    ]
    stack_model = StackingRegressor(estimators=estimators, final_estimator=Ridge())
    stack_model.fit(X_train, y_train)

    stack_preds = stack_model.predict(X_test)
    stack_mae = mean_absolute_error(y_test, stack_preds)
    stack_rmse = mean_squared_error(y_test, stack_preds) ** 0.5

    mlflow.log_param("model_type", "stacking_ensemble")
    mlflow.log_metric("MAE", stack_mae)
    mlflow.log_metric("RMSE", stack_rmse)

    mlflow.sklearn.log_model(
        stack_model,
        name="model",  # or artifact_path="model"
        registered_model_name="pgcb_demand_model",
        serialization_format="pickle",  # <-- add this
    )

    print("Stacking MAE:", stack_mae)
    print("Stacking RMSE:", stack_rmse)