"""Adaptador de datos: HuggingFace -> objetos de dominio."""
from datasets import load_dataset

from .config import DataConfig
from .domain import DatasetSplits, Split
from .interfaces import DatasetLoader


class HuggingFaceDatasetLoader(DatasetLoader):
    def __init__(self, config: DataConfig):
        self._cfg = config

    def load(self) -> DatasetSplits:
        raw = load_dataset("SetFit/amazon_reviews_multi_es")
        return DatasetSplits(
            train=self._to_split(raw["train"]),
            validation=self._to_split(raw["validation"]),
            test=self._to_split(raw["test"]),
        )

    def _to_split(self, partition) -> Split:
        df = partition.to_pandas()
        return Split(texts=df[self._cfg.text_column], labels=df[self._cfg.label_column])
