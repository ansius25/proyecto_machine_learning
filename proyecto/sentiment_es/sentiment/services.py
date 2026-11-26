"""Casos de uso. Dependen solo de abstracciones (DIP) y cada uno tiene
una única razón para cambiar (SRP)."""
import logging
import tempfile
from pathlib import Path
from typing import Iterable, List

from .config import AppConfig
from .domain import Candidate, EvaluationResult, SelectedModel, Split
from .evaluation import ModelEvaluator
from .interfaces import ArtifactWriter, ExperimentTracker
from .models import SentimentPipelineFactory

log = logging.getLogger(__name__)


class ModelSelectionService:
    """FASE 1: entrena cada candidato y elige el mejor según VALIDATION."""

    def __init__(self, factory: SentimentPipelineFactory,
                 evaluator: ModelEvaluator, tracker: ExperimentTracker):
        self._factory = factory
        self._evaluator = evaluator
        self._tracker = tracker

    def select_best(self, candidates: Iterable[Candidate],
                    train: Split, validation: Split) -> SelectedModel:
        best: SelectedModel | None = None

        for candidate in candidates:
            with self._tracker.start_run(f"Val_{candidate.name}"):
                pipeline = self._factory.create(candidate.estimator)
                pipeline.fit(train.texts, train.labels)
                result = self._evaluator.evaluate(pipeline, validation)

                log.info("[%s] Val Accuracy: %.4f | F1: %.4f",
                         candidate.name, result.accuracy, result.f1_weighted)
                self._log_candidate(candidate, result)

                if best is None or result.f1_weighted > best.validation_result.f1_weighted:
                    best = SelectedModel(candidate.name, pipeline, result)

        if best is None:
            raise ValueError("No se proporcionaron candidatos.")
        return best

    def _log_candidate(self, candidate: Candidate, result: EvaluationResult) -> None:
        self._tracker.log_params({
            "fase": "validacion",
            "modelo": candidate.name,
            **{f"clf__{k}": v for k, v in candidate.estimator.get_params().items()},
        })
        self._tracker.log_metrics({
            "val_accuracy": result.accuracy,
            "val_f1_weighted": result.f1_weighted,
        })


class FinalEvaluationService:
    """FASE 2: evalúa SOLO el ganador sobre TEST y registra artefactos."""

    def __init__(self, evaluator: ModelEvaluator, tracker: ExperimentTracker,
                 artifact_writers: List[ArtifactWriter], model_artifact_name: str):
        self._evaluator = evaluator
        self._tracker = tracker
        self._writers = artifact_writers
        self._model_artifact_name = model_artifact_name

    def run(self, selected: SelectedModel, test: Split) -> EvaluationResult:
        with self._tracker.start_run(f"FINAL_TEST_{selected.name}"):
            result = self._evaluator.evaluate(selected.pipeline, test)

            log.info("TEST Accuracy: %.4f | F1: %.4f", result.accuracy, result.f1_weighted)
            log.info("\n%s", result.report)

            self._tracker.log_params({
                "fase": "evaluacion_final_test",
                "modelo_ganador": selected.name,
            })
            self._tracker.log_metrics({
                "test_accuracy": result.accuracy,
                "test_f1_weighted": result.f1_weighted,
            })

            with tempfile.TemporaryDirectory() as tmp:
                for writer in self._writers:
                    path = writer.write(selected.name, result, Path(tmp))
                    self._tracker.log_artifact(path)

            self._tracker.log_model(selected.pipeline, self._model_artifact_name)
        return result
