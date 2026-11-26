"""Inferencia: el pipeline ya incluye el preprocesamiento."""
from typing import List, Sequence

from .domain import Prediction


class SentimentPredictor:
    def __init__(self, model):
        self._model = model

    def predict(self, texts: Sequence[str]) -> List[Prediction]:
        labels = self._model.predict(list(texts))
        return [Prediction(text=t, label=int(l)) for t, l in zip(texts, labels)]
