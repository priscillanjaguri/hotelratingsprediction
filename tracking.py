"""Shared local MLflow tracking for the notebook and training script."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline


def fit_and_track(name, model, X_train, y_train, X_test, y_test):
    database = Path(__file__).resolve().with_name("mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{database.as_posix()}")
    mlflow.set_experiment("Restaurant ratings")
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        fitted = getattr(model, "best_estimator_", model)
        estimator = fitted.steps[-1][1] if isinstance(fitted, Pipeline) else fitted
        mlflow.log_params({
            "estimator": type(estimator).__name__,
            "train_rows": len(y_train),
            "test_rows": len(y_test),
            "features": X_train.shape[1],
            **estimator.get_params(deep=False),
        })
        if hasattr(X_train, "columns"):
            mlflow.log_dict({"columns": list(X_train.columns)}, "features.json")
        if hasattr(model, "best_params_"):
            mlflow.log_dict(model.best_params_, "best_params.json")
            mlflow.log_metric("cv_mae", -model.best_score_)
        mlflow.log_metrics({
            "mae": mean_absolute_error(y_test, predictions),
            "rmse": root_mean_squared_error(y_test, predictions),
            "r2": r2_score(y_test, predictions),
        })
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            joblib.dump(fitted, path)
            mlflow.log_artifact(str(path))
        return predictions
