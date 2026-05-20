"""Sintese clinica: combina achados de video + audio em parecer humanizado."""
from __future__ import annotations

from app.modules import azure_integration
from app.utils.logger import get_audit_logger

logger = get_audit_logger(__name__)


SYSTEM_PROMPT = """Voce e um assistente clinico especializado em saude da mulher.
Seu papel e INTERPRETAR resultados de modelos de IA (visao + voz) e gerar um
PARECER CLINICO HUMANIZADO em portugues brasileiro.

REGRAS OBRIGATORIAS:
1. NUNCA emita diagnostico definitivo - voce e apoio a decisao medica.
2. SEMPRE indique os achados objetivos antes das hipoteses.
3. SEMPRE sugira proximos passos (exames complementares, encaminhamentos).
4. Linguagem: tecnica, empatica, sem alarmismo.
5. Se houver sinais de violencia ou risco psicologico, sinalize com clareza
   e mencione a importancia da escuta acolhedora.
6. Limite-se a 4 paragrafos curtos.
"""


def synthesize(
    video_result: dict | None,
    audio_result: dict | None,
    consultation_type: str,
    patient_id: str,
) -> dict:
    prompt = _build_prompt(video_result, audio_result, consultation_type)
    logger.info("sintese_iniciada", extra={
        "patient_id": patient_id,
        "consultation_type": consultation_type,
    })
    report = azure_integration.chat_completion(
        prompt=prompt, system=SYSTEM_PROMPT, temperature=0.3,
    )
    return {"report": report, "prompt_used": prompt}


def _build_prompt(
    video_result: dict | None,
    audio_result: dict | None,
    consultation_type: str,
) -> str:
    parts = [f"**Contexto da consulta:** {consultation_type}.", ""]

    if video_result:
        parts.append("**Achados de video (YOLOv8 - endometriose):**")
        parts.append(f"- Frames processados: {video_result.get('total_frames', 0)}")
        parts.append(
            f"- Frames com deteccao positiva: {video_result.get('positives_count', 0)} "
            f"({video_result.get('positive_ratio', 0):.1%} do total)"
        )
        parts.append(f"- Confianca maxima: {video_result.get('max_confidence', 0):.2%}")
        det_per_class = video_result.get("detections_per_class", {})
        if det_per_class:
            parts.append(f"- Classes detectadas: {det_per_class}")
        parts.append("")

    if audio_result:
        parts.append("**Achados de audio (Random Forest):**")
        parts.append(f"- Emocao predominante: {audio_result.get('predicted_emotion')}")
        parts.append(f"- Confianca: {audio_result.get('confidence', 0):.2%}")
        probs = audio_result.get("emotion_probabilities", {})
        if probs:
            probs_fmt = ", ".join(f"{k}={v:.2%}" for k, v in probs.items())
            parts.append(f"- Distribuicao: {probs_fmt}")
        if audio_result.get("uncertain"):
            parts.append("- Confianca abaixo do limiar - revisao recomendada.")
        transcript = audio_result.get("transcript")
        if transcript:
            parts.append(f"- Transcricao: \"{transcript}\"")
        parts.append("")

    parts.append(
        "Com base nos achados acima, redija um PARECER CLINICO humanizado, "
        "destacando: (1) sintese dos achados, (2) hipoteses a considerar, "
        "(3) proximos passos sugeridos, (4) sinais de alerta para a equipe."
    )
    return "\n".join(parts)
