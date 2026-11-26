"""Composition Root: único lugar donde se eligen las implementaciones
concretas y se ensamblan las dependencias (inyección de dependencias)."""
from .config import AppConfig
from .data import HuggingFaceDatasetLoader
from .evaluation import ModelEvaluator
from .models import SentimentPipelineFactory
from .preprocessing import SpanishTextCleaner
from .reporting import ConfusionMatrixPlotter, TextReportWriter
from .services import FinalEvaluationService, ModelSelectionService
from .stopwords_provider import NltkStopwordProvider
from .tracking import MlflowTracker


def build_services(config: AppConfig):
    tracker = MlflowTracker()
    tracker.set_experiment(config.tracking.experiment_name)

    loader = HuggingFaceDatasetLoader(config.data)
    factory = SentimentPipelineFactory(
        vectorizer_config=config.vectorizer,
        preprocessor=SpanishTextCleaner(),
        stopword_provider=NltkStopwordProvider(
            config.text.stopwords_language, config.text.keep_words),
    )
    evaluator = ModelEvaluator()

    selection = ModelSelectionService(factory, evaluator, tracker)
    final_eval = FinalEvaluationService(
        evaluator, tracker,
        artifact_writers=[TextReportWriter(), ConfusionMatrixPlotter(config.class_names)],
        model_artifact_name=config.tracking.final_model_artifact_name,
    )
    return loader, selection, final_eval
