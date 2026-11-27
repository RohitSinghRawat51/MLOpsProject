import os

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestRegressor

TARGET = "Global_active_power"
FEATURES = [
    "hour", "day_of_week", "month", "is_weekend",
    "Global_active_power_lag_1h", "Global_active_power_lag_24h", "Global_active_power_lag_168h",
    "Global_active_power_roll_mean_24h", "Global_active_power_roll_std_24h",
]
MODEL_NAME = "electricity-forecaster"

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("electricity-forecasting")
client = MlflowClient()


def has_champion():
    try:
        client.get_model_version_by_alias(MODEL_NAME, "champion")
        return True
    except MlflowException:
        return False


if has_champion():
    print("A champion already exists; nothing to do.")
else:
    train = pd.read_csv("data/train.csv", index_col=0, parse_dates=True)
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train[TARGET])

    with mlflow.start_run(run_name="initial_champion"):
        mlflow.log_params({"train_period": "2006-2008", "n_estimators": 100, "max_depth": 10})
        mlflow.log_metric("train_rows", len(train))
        mlflow.set_tag("gate", "initial")
        sample = train[FEATURES].head(5).astype("float64")
        mlflow.sklearn.log_model(
            model, name="model", signature=infer_signature(sample, model.predict(sample)),
            registered_model_name=MODEL_NAME, skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
    client.set_model_version_tag(MODEL_NAME, version, "gate", "initial")
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    print(f"No champion found: registered v{version} as champion.")