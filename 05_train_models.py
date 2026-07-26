import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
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
    model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds, squared=False)

    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 12)
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.sklearn.log_model(model, "model")

    print("MAE:", mae)
    print("RMSE:", rmse)
    