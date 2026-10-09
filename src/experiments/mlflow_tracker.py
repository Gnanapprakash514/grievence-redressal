"""MLflow offline experiment tracking integration."""
import os
import subprocess
import mlflow
from pathlib import Path
from typing import Dict, Any, List, Optional
from src.config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME

def get_git_commit() -> str:
    """Retrieves current git commit hash if repository exists."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        return commit
    except Exception:
        return "git-initial-uncommitted"

class ExperimentTracker:
    """Wrapper logging parameters, metrics, curves, and artifacts to MLflow."""
    def __init__(self, experiment_name: str = MLFLOW_EXPERIMENT_NAME):
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(experiment_name)
        self.git_commit = get_git_commit()

    def log_experiment_run(
        self,
        run_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        history: Optional[Dict[str, List[float]]] = None,
        artifact_paths: Optional[List[Path]] = None
    ):
        """Logs a single real experiment execution."""
        with mlflow.start_run(run_name=run_name):
            # Log params including git commit
            full_params = dict(params)
            full_params["git_commit"] = self.git_commit
            for k, v in full_params.items():
                mlflow.log_param(k, v)

            # Log summary metrics
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, float(v))

            # Log step-by-step curve metrics across epochs
            if history:
                epochs = len(history.get("train_loss", []))
                for ep in range(epochs):
                    step_metrics = {}
                    for metric_name, values in history.items():
                        if ep < len(values):
                            step_metrics[metric_name] = values[ep]
                    mlflow.log_metrics(step_metrics, step=ep + 1)

            # Log artifacts
            if artifact_paths:
                for a_path in artifact_paths:
                    if Path(a_path).exists():
                        mlflow.log_artifact(str(a_path))
