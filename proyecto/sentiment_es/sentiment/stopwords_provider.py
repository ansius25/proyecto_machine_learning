"""Proveedor de stopwords basado en NLTK."""
from typing import FrozenSet, List

import nltk
from nltk.corpus import stopwords

from .interfaces import StopwordProvider


class NltkStopwordProvider(StopwordProvider):
    def __init__(self, language: str, keep_words: FrozenSet[str]):
        self._language = language
        self._keep = keep_words

    def get(self) -> List[str]:
        nltk.download("stopwords", quiet=True)
        return [w for w in stopwords.words(self._language) if w not in self._keep]
