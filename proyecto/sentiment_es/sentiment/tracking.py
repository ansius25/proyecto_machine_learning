"""Implementaciones de ExperimentTracker (LSP: son intercambiables)."""
from contextlib import nullcontext
from pathlib import Path
from typing import ContextManager, Dict

import mlflow
import mlflow.sklearn

from .interfaces import ExperimentTracker


class MlflowTracker(ExperimentTracker):
    def set_experiment(self, name: str) -> None:
        mlflow.set_experiment(name)

    def start_run(self, run_name: str) -> ContextManager:
        return mlflow.start_run(run_name=run_name)

    def log_params(self, params: Dict) -> None:
        mlflow.log_params(params)

    def log_metrics(self, metrics: Dict[str, float]) -> None:
        mlflow.log_metrics(metrics)

    def log_artifact(self, path: Path) -> None:
        mlflow.log_artifact(str(path))

    def log_model(self, model, artifact_name: str) -> None:
        mlflow.sklearn.log_model(
            model,
            name=artifact_name,
            skops_trusted_types=["sentiment.preprocessing.SpanishTextCleaner"],
        )

class NullTracker(ExperimentTracker):
    """No registra nada. Útil para pruebas unitarias o ejecuciones rápidas."""

    def set_experiment(self, name: str) -> None: pass
    def start_run(self, run_name: str) -> ContextManager: return nullcontext()
    def log_params(self, params: Dict) -> None: pass
    def log_metrics(self, metrics: Dict[str, float]) -> None: pass
    def log_artifact(self, path: Path) -> None: pass
    def log_model(self, model, artifact_name: str) -> None: pass
