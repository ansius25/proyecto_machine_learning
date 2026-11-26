"""Abstracciones (DIP). Los servicios dependen de estos contratos,
nunca de MLflow, HuggingFace o NLTK directamente."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ContextManager, Dict, List

from .domain import DatasetSplits, EvaluationResult


class DatasetLoader(ABC):
    @abstractmethod
    def load(self) -> DatasetSplits: ...


class TextPreprocessor(ABC):
    @abstractmethod
    def __call__(self, text: str) -> str: ...


class StopwordProvider(ABC):
    @abstractmethod
    def get(self) -> List[str]: ...


class ExperimentTracker(ABC):
    @abstractmethod
    def set_experiment(self, name: str) -> None: ...

    @abstractmethod
    def start_run(self, run_name: str) -> ContextManager: ...

    @abstractmethod
    def log_params(self, params: Dict) -> None: ...

    @abstractmethod
    def log_metrics(self, metrics: Dict[str, float]) -> None: ...

    @abstractmethod
    def log_artifact(self, path: Path) -> None: ...

    @abstractmethod
    def log_model(self, model, artifact_name: str) -> None: ...


class ArtifactWriter(ABC):
    """Genera un archivo a partir de un resultado de evaluación."""

    @abstractmethod
    def write(self, model_name: str, result: EvaluationResult, directory: Path) -> Path: ...
