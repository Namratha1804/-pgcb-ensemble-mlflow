from mlflow.tracking import MlflowClient

client = MlflowClient()
model_name = "pgcb_demand_model"

versions = client.search_model_versions(f"name='{model_name}'")

best_version = None
best_mae = float("inf")

for v in versions:
    run = client.get_run(v.run_id)
    mae = run.data.metrics.get("MAE")
    if mae is not None and mae < best_mae:
        best_mae = mae
        best_version = v.version

client.set_registered_model_alias(model_name, "production", best_version)
print(f"Version {best_version} (MAE={best_mae}) promoted to 'production' alias")
