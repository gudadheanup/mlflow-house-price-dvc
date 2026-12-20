# ---- Step 7: Train 9 Random Forest models and track them with MLflow ----
import os
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
 
TARGET = "median_house_value"
 
# The MLflow server; the Airflow DAG sets MLFLOW_TRACKING_URI to reach your laptop
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment("house_price_prediction")
 
# ---- Read the train and validation data made by split.py (test.csv stays unused) ----
train = pd.read_csv("data/processed/train.csv")
validation = pd.read_csv("data/processed/validation.csv")
X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
X_val, y_val = validation.drop(columns=[TARGET]), validation[TARGET]
 
# ---- Which data version is this? The md5 DVC wrote in data/processed.dvc ----
data_version = "not versioned"
if os.path.exists("data/processed.dvc"):
    with open("data/processed.dvc") as f:
        data_version = yaml.safe_load(f)["outs"][0]["md5"]
# ---- 3 x 3 = 9 combinations, so 9 MLflow runs ----
for n_estimators in [100, 300]:
    for max_depth in [15, 20]:
        with mlflow.start_run(run_name=f"rf_n{n_estimators}_d{max_depth}"):
            # Pipeline: fill missing values with the median, then the Random Forest.
            # fit() learns the median from the training data only.
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("forest", RandomForestRegressor(
                    n_estimators=n_estimators, max_depth=max_depth,
                    random_state=42, n_jobs=-1,
                )),
            ])
            model.fit(X_train, y_train)
 
            # Score the model on the validation data (the test data is kept for the final check in Module 06)
            y_pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            mae = mean_absolute_error(y_val, y_pred)
            r2 = r2_score(y_val, y_pred)
 
            # Log settings, scores, tags and the model
            mlflow.log_params({"n_estimators": n_estimators, "max_depth": max_depth})
            mlflow.log_metrics({"val_rmse": rmse, "val_mae": mae, "val_r2": r2})
            mlflow.set_tags({"model_type": "RandomForestRegressor", "data_version": data_version})
            # Keep the EDA report of this data next to the model
            if os.path.exists("reports/eda_report.html"):
                mlflow.log_artifact("reports/eda_report.html", artifact_path="eda")
            mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=X_train.head(3),
                skops_trusted_types=["sklearn.tree._tree.Tree", "numpy.dtype"],
            )
            print(f"n_estimators={n_estimators:<3} max_depth={max_depth:<2} "
                  f"val_RMSE={rmse:,.0f}  val_MAE={mae:,.0f}  val_R2={r2:.3f}")
