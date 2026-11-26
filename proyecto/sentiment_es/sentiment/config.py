"""Configuración centralizada e inmutable (sin 'números mágicos' dispersos)."""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class DataConfig:
    dataset_name: str = "SetFit/amazon_reviews_multi_es"
    text_column: str = "text"
    label_column: str = "label"


@dataclass(frozen=True)
class VectorizerConfig:
    max_features: int = 20_000
    ngram_range: Tuple[int, int] = (1, 2)
    sublinear_tf: bool = True


@dataclass(frozen=True)
class TextConfig:
    stopwords_language: str = "spanish"
    # Negaciones/intensificadores que NO deben eliminarse como stopwords
    keep_words: frozenset = frozenset(
        {"no", "ni", "sin", "nunca", "jamás", "tampoco", "nada", "poco", "muy"}
    )


@dataclass(frozen=True)
class TrackingConfig:
    experiment_name: str = "Clasificacion_Sentimientos_Amazon_ES_Pro"
    final_model_artifact_name: str = "pipeline_produccion"


@dataclass(frozen=True)
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    vectorizer: VectorizerConfig = field(default_factory=VectorizerConfig)
    text: TextConfig = field(default_factory=TextConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    class_names: Tuple[str, ...] = ("1★", "2★", "3★", "4★", "5★")
