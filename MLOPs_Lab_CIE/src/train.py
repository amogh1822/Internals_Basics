import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("job_completion_min", axis=1)
y = df["job_completion_min"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Set MLflow experiment
mlflow.set_experiment("gpuforge-job-completion-min")

def evaluate_model(model, name):
    with mlflow.start_run(run_name=name):

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

        mlflow.log_param("model", name)
        mlflow.log_metrics({
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape
        })
        mlflow.set_tag("project_phase", "model_selection")

        mlflow.sklearn.log_model(model, name)

        return {
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape,
            "model": model
        }

# Train models
rf = evaluate_model(RandomForestRegressor(random_state=42), "RandomForest")
gb = evaluate_model(GradientBoostingRegressor(random_state=42), "GradientBoosting")

models = [rf, gb]

# Select best model
best = min(models, key=lambda x: x["rmse"])

# Save model
joblib.dump(best["model"], "models/best_model.pkl")

# Save results JSON
output = {
    "experiment_name": "gpuforge-job-completion-min",
    "models": [
        {k: v for k, v in rf.items() if k != "model"},
        {k: v for k, v in gb.items() if k != "model"}
    ],
    "best_model": best["name"],
    "best_metric_name": "rmse",
    "best_metric_value": best["rmse"]
}

with open("results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 1 Completed")