"""Avaliacao de thresholds e geracao de alertas clinicos."""
from __future__ import annotations

import os

from app.utils.logger import get_audit_logger

logger = get_audit_logger(__name__)


def evaluate(
    video_result: dict | None,
    audio_result: dict | None,
    alert_conf_threshold: float | None = None,
) -> list[str]:
    if alert_conf_threshold is None:
        alert_conf_threshold = float(os.getenv("YOLO_ALERT_CONFIDENCE", 0.70))

    triggered: list[str] = []

    if video_result:
        max_conf = video_result.get("max_confidence", 0)
        if max_conf >= alert_conf_threshold:
            triggered.append(
                f"Alta probabilidade de endometriose (confianca max. {max_conf:.2%}). "
                "Avaliacao do ginecologista e exame complementar recomendados."
            )

        positive_ratio = video_result.get("positive_ratio", 0)
        if positive_ratio > 0.30:
            triggered.append(
                f"Persistencia de achados positivos ({positive_ratio:.1%} dos frames) - "
                "indica padrao consistente, nao artefato isolado."
            )

    if audio_result:
        emotion = audio_result.get("predicted_emotion")
        conf = audio_result.get("confidence", 0)

        if emotion in ("sad", "fearful") and conf > 0.70:
            mapping = {
                "sad": "Sinais vocais compativeis com humor deprimido - investigar "
                       "depressao pos-parto, fadiga hormonal ou luto recente.",
                "fearful": "Sinais vocais de medo / ansiedade aguda - considerar "
                           "triagem para violencia domestica ou transtorno ansioso.",
            }
            triggered.append(mapping[emotion])

        if emotion == "angry" and conf > 0.70:
            triggered.append(
                "Irritabilidade vocal acentuada - pode indicar TPM grave, "
                "alteracoes hormonais ou estresse situacional."
            )

    if triggered:
        logger.warning("alertas_disparados", extra={"alerts": triggered})

    return triggered


def send_webhook(message: str) -> bool:
    webhook_url = os.getenv("ALERT_WEBHOOK_URL")
    if not webhook_url:
        return False
    # TODO: requests.post(webhook_url, json={"text": message})
    logger.info("webhook_enviado", extra={"webhook": webhook_url})
    return True
