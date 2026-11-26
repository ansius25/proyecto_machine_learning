"""Cálculo de métricas, separado del entrenamiento y del tracking."""
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from .domain import EvaluationResult, Split


class ModelEvaluator:
    def evaluate(self, model, split: Split) -> EvaluationResult:
        predictions = model.predict(split.texts)
        return EvaluationResult(
            accuracy=accuracy_score(split.labels, predictions),
            f1_weighted=f1_score(split.labels, predictions, average="weighted"),
            report=classification_report(split.labels, predictions, digits=4),
            confusion_matrix=confusion_matrix(split.labels, predictions),
        )
