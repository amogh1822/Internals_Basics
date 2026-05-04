import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

client = MlflowClient()
model_name = "gpuforge-job-completion-min-predictor"

# -----------------------------
# STEP 1: Set version 1 as LIVE
# -----------------------------
client.set_registered_model_alias(model_name, "live", 1)

# -----------------------------
# STEP 2: Train challenger model (random_state=99)
# -----------------------------
df = pd.read_csv("data/training_data.csv")

X = df.drop("job_completion_min", axis=1)
y = df["job_completion_min"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run() as run:

    challenger_model = RandomForestRegressor(random_state=99)
    challenger_model.fit(X_train, y_train)

    preds = challenger_model.predict(X_test)
    rmse_new = np.sqrt(mean_squared_error(y_test, preds))

    mlflow.log_metric("rmse", rmse_new)

    # Log model
    mlflow.sklearn.log_model(challenger_model, "model")

    # Register as new version (Version 2)
    model_uri = f"runs:/{run.info.run_id}/model"
    result = mlflow.register_model(model_uri, model_name)

    challenger_version = int(result.version)

# -----------------------------
# STEP 3: Get RMSE of Version 1
# -----------------------------
versions = client.search_model_versions(f"name='{model_name}'")

v1 = [v for v in versions if int(v.version) == 1][0]

run_v1 = mlflow.get_run(v1.run_id)
rmse_v1 = run_v1.data.metrics["rmse"]

# -----------------------------
# STEP 4: Compare models
# -----------------------------
if rmse_new < rmse_v1:
    client.set_registered_model_alias(model_name, "live", challenger_version)
    champion = challenger_version
    action = "promoted"
else:
    champion = 1
    action = "kept"

# -----------------------------
# STEP 5: Save JSON output
# -----------------------------
output = {
    "registered_model_name": model_name,
    "alias_name": "live",
    "champion_version": champion,
    "challenger_version": challenger_version,
    "action": action
}

with open("results/step4_s7.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 4 Completed")