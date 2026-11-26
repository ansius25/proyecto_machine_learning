"""Punto de entrada: orquesta el flujo completo."""
import logging

from sentiment.bootstrap import build_services
from sentiment.config import AppConfig
from sentiment.inference import SentimentPredictor
from sentiment.models import default_candidates

NEW_REVIEWS = [
    "Pésimo producto, llegó roto y el soporte técnico nunca me respondió.",
    "No es lo que esperaba, el material se siente muy barato para el precio.",
    "Cumple su función básica, está aceptable pero nada extraordinario.",
    "Muy buena calidad y llegó rápido, aunque el empaque venía un poco golpeado.",
    "Excelente compra, superó totalmente mis expectativas, lo recomiendo al cien.",
]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = AppConfig()
    loader, selection, final_eval = build_services(config)

    data = loader.load()

    logging.info("--- FASE 1: Selección de modelos (Validation) ---")
    best = selection.select_best(default_candidates(), data.train, data.validation)

    logging.info("--- FASE 2: Evaluación final en TEST (%s) ---", best.name)
    final_eval.run(best, data.test)

    logging.info("--- FASE 3: Inferencia en vivo ---")
    predictor = SentimentPredictor(best.pipeline)
    for p in predictor.predict(NEW_REVIEWS):
        logging.info("Reseña: '%s' --> %d estrellas (Clase %d)", p.text, p.stars, p.label)


if __name__ == "__main__":
    main()
