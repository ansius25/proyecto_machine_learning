"""Objetos de dominio: datos puros, sin lógica de infraestructura."""
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator


@dataclass(frozen=True)
class Split:
    texts: pd.Series
    labels: pd.Series


@dataclass(frozen=True)
class DatasetSplits:
    train: Split
    validation: Split
    test: Split


@dataclass(frozen=True)
class Candidate:
    """Un clasificador con nombre, candidato a ser el modelo ganador."""
    name: str
    estimator: BaseEstimator


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    f1_weighted: float
    report: str
    confusion_matrix: Any  # np.ndarray


@dataclass(frozen=True)
class SelectedModel:
    name: str
    pipeline: Any
    validation_result: EvaluationResult


@dataclass(frozen=True)
class Prediction:
    text: str
    label: int

    @property
    def stars(self) -> int:
        return self.label + 1
