"""Limpieza de texto. Es un objeto 'callable' y picklable, por lo que se
incrusta dentro del Pipeline: el modelo de producción recibe texto crudo."""
import re

from .interfaces import TextPreprocessor


class SpanishTextCleaner(TextPreprocessor):
    """Normaliza texto en español conservando acentos y eñes."""

    _NON_LETTERS = re.compile(r"[^a-záéíóúüñ\s]")
    _SPACES = re.compile(r"\s+")

    def __call__(self, text: str) -> str:
        text = str(text).lower()
        text = self._NON_LETTERS.sub(" ", text)
        return self._SPACES.sub(" ", text).strip()
