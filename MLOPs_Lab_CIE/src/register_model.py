import mlflow
from mlflow.tracking import MlflowClient
import json

model_name = "gpuforge-job-completion-min-predictor"

client = MlflowClient()

# Get all runs sorted by RMSE (ascending)
runs = mlflow.search_runs(experiment_names=["gpuforge-job-completion-min"])


# Pick best run
best_run = runs.iloc[0]
run_id = best_run.run_id

# IMPORTANT: match model artifact name used in train.py
# (we logged models with names "RandomForest" and "GradientBoosting")
model_uri = f"runs:/{run_id}/GradientBoosting"

# Register model
result = mlflow.register_model(model_uri, model_name)

# Prepare output
output = {
    "registered_model_name": model_name,
    "version": result.version,
    "run_id": run_id,
    "source_metric": "rmse",
    "source_metric_value": float(best_run["metrics.rmse"])
}

# Save JSON
with open("results/step3_s6.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 3 Completed")