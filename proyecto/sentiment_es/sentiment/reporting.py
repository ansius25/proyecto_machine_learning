"""Generadores de artefactos. Cada clase produce un único tipo de archivo."""
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")  # backend sin interfaz gráfica (servidores / CI)
import matplotlib.pyplot as plt
import seaborn as sns

from .domain import EvaluationResult
from .interfaces import ArtifactWriter


class TextReportWriter(ArtifactWriter):
    def write(self, model_name: str, result: EvaluationResult, directory: Path) -> Path:
        path = directory / "reporte_clasificacion_final.txt"
        path.write_text(
            f"Modelo Ganador: {model_name}\n"
            f"Test Accuracy: {result.accuracy:.4f} | Test F1-Score: {result.f1_weighted:.4f}\n\n"
            f"{result.report}",
            encoding="utf-8",
        )
        return path


class ConfusionMatrixPlotter(ArtifactWriter):
    def __init__(self, class_names: Sequence[str]):
        labels = [f"{name} ({i})" for i, name in enumerate(class_names)]
        self._labels = labels

    def write(self, model_name: str, result: EvaluationResult, directory: Path) -> Path:
        path = directory / "matriz_confusion_final.png"
        plt.figure(figsize=(8, 6))
        sns.heatmap(result.confusion_matrix, annot=True, fmt="d", cmap="Blues",
                    xticklabels=self._labels, yticklabels=self._labels)
        plt.title(f"Matriz de Confusión Final (Test) - {model_name}")
        plt.xlabel("Predicción del Modelo")
        plt.ylabel("Calificación Real")
        plt.tight_layout()
        plt.savefig(path, dpi=300)
        plt.close()
        return path
