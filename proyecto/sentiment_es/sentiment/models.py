"""Construcción de pipelines y catálogo de candidatos.

OCP: para añadir un modelo basta con agregar un Candidate a la lista
(o crear otra función/lista de candidatos); no se modifica ningún servicio."""
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .config import VectorizerConfig
from .domain import Candidate
from .interfaces import StopwordProvider, TextPreprocessor


class SentimentPipelineFactory:
    """Responsabilidad única: ensamblar TF-IDF + clasificador."""

    def __init__(
        self,
        vectorizer_config: VectorizerConfig,
        preprocessor: TextPreprocessor,
        stopword_provider: StopwordProvider,
    ):
        self._cfg = vectorizer_config
        self._preprocessor = preprocessor
        self._stopwords = stopword_provider.get()

    def create(self, classifier) -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(
                preprocessor=self._preprocessor,
                max_features=self._cfg.max_features,
                ngram_range=self._cfg.ngram_range,
                stop_words=self._stopwords,
                sublinear_tf=self._cfg.sublinear_tf,
            )),
            ("clf", classifier),
        ])


def default_candidates() -> List[Candidate]:
    return [
        Candidate("NB_Multinomial_alpha1.0", MultinomialNB(alpha=1.0)),
        Candidate("NB_Multinomial_alpha0.5", MultinomialNB(alpha=0.5)),
        Candidate("LogReg_C0.5", LogisticRegression(max_iter=500, C=0.5)),
        Candidate("LogReg_C1.0", LogisticRegression(max_iter=500, C=1.0)),
        Candidate("LogReg_C2.0", LogisticRegression(max_iter=500, C=2.0)),
    ]
