"""App Streamlit - saude da mulher multimodal."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
from dotenv import load_dotenv

from app.modules import (
    alerts,
    audio_analysis,
    azure_integration,
    multimodal_orchestrator,
    video_analysis,
)
from app.utils.logger import get_audit_logger

load_dotenv()
logger = get_audit_logger(__name__)

st.set_page_config(
    page_title="Saude da Mulher - IA Multimodal",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_sidebar() -> dict:
    st.sidebar.title("Saude da Mulher - IA")
    st.sidebar.caption("Tech Challenge Fase 4")
    st.sidebar.markdown("---")

    st.sidebar.subheader("Contexto clinico")
    consultation_type = st.sidebar.selectbox(
        "Tipo de atendimento",
        [
            "Consulta ginecologica",
            "Pre-natal",
            "Pos-parto",
            "Triagem de violencia",
            "Cirurgia laparoscopica (endometriose)",
        ],
    )
    patient_id = st.sidebar.text_input("ID da paciente (anonimizado)", value="PT-0001")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Thresholds")
    yolo_conf = st.sidebar.slider(
        "Confianca minima YOLO", 0.0, 1.0,
        float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", 0.50)), 0.05,
    )
    alert_conf = st.sidebar.slider(
        "Confianca para alerta", 0.0, 1.0,
        float(os.getenv("YOLO_ALERT_CONFIDENCE", 0.70)), 0.05,
    )

    st.sidebar.markdown("---")
    if azure_integration.check_azure_credentials():
        st.sidebar.success("Azure OpenAI conectado")
    elif azure_integration.check_openai_available():
        st.sidebar.success("OpenAI conectado")
    else:
        st.sidebar.warning("LLM nao configurado (modo offline)")

    return {
        "consultation_type": consultation_type,
        "patient_id": patient_id,
        "yolo_confidence": yolo_conf,
        "alert_confidence": alert_conf,
        "azure_available": azure_integration.check_openai_available(),
    }


def save_upload(uploaded_file, suffix: str = "") -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.read())
    tmp.close()
    return tmp.name


def render_video_results(result: dict) -> None:
    st.subheader("Analise de video")
    st.metric("Frames analisados", result.get("total_frames", 0))
    st.metric("Deteccoes positivas", result.get("positives_count", 0))
    st.metric("Confianca maxima", f"{result.get('max_confidence', 0):.2%}")
    if result.get("evidence_frame_path"):
        st.image(
            result["evidence_frame_path"],
            caption="Frame de maior confianca",
            use_container_width=True,
        )


def render_audio_results(result: dict) -> None:
    st.subheader("Analise de audio")
    probs = result.get("emotion_probabilities", {})
    if probs:
        for emocao, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            st.write(f"**{emocao}**: {prob:.1%}")
    st.metric("Emocao predominante", result.get("predicted_emotion", "-"))
    st.metric("Confianca", f"{result.get('confidence', 0):.1%}")
    if result.get("uncertain"):
        st.warning("Confianca baixa - revisao clinica obrigatoria.")
    transcript = result.get("transcript")
    if transcript:
        st.markdown("**Transcricao:**")
        st.write(transcript)


def main() -> None:
    config = render_sidebar()

    st.title("Plataforma Multimodal de IA para Saude da Mulher")
    st.markdown(
        "Analise de video + audio com sintese clinica por LLM e validacao "
        "Human-in-the-Loop. Esta ferramenta e um apoio diagnostico - **nunca "
        "substitui avaliacao medica**."
    )
    st.markdown("---")

    col_up1, col_up2 = st.columns(2)
    with col_up1:
        st.subheader("Video clinico")
        video_file = st.file_uploader(
            "Video (.mp4, .mov, .avi)",
            type=["mp4", "mov", "avi"],
            key="video_upload",
        )
    with col_up2:
        st.subheader("Audio da consulta")
        audio_file = st.file_uploader(
            "Audio (.wav, .mp3, .m4a)",
            type=["wav", "mp3", "m4a"],
            key="audio_upload",
        )

    if not (video_file or audio_file):
        st.info("Envie pelo menos um arquivo para iniciar a analise.")
        return

    if not st.button("Iniciar analise", type="primary", use_container_width=True):
        return

    logger.info("consulta_iniciada", extra={
        "patient_id": config["patient_id"],
        "type": config["consultation_type"],
    })

    video_result: dict | None = None
    audio_result: dict | None = None

    try:
        if video_file:
            print("DEBUG TERMINAL: iniciando video", flush=True)
            with st.status("Analisando video...", expanded=True) as status:
                tmp = save_upload(video_file, suffix=Path(video_file.name).suffix)
                print(f"DEBUG TERMINAL: video temp={tmp}", flush=True)
                video_result = video_analysis.process_video(
                    video_path=tmp,
                    conf_threshold=config["yolo_confidence"],
                    progress_callback=lambda p: status.update(
                        label=f"Analisando video... {int(p * 100)}%"
                    ),
                )
                print(f"DEBUG TERMINAL: video OK frames={video_result.get('total_frames')} positives={video_result.get('positives_count')}", flush=True)
                status.update(label="Video analisado", state="complete")

        if audio_file:
            print("DEBUG TERMINAL: iniciando audio", flush=True)
            with st.status("Analisando audio...", expanded=True) as status:
                tmp = save_upload(audio_file, suffix=Path(audio_file.name).suffix)
                print(f"DEBUG TERMINAL: audio temp={tmp}", flush=True)
                audio_result = audio_analysis.process_audio(
                    audio_path=tmp,
                    use_whisper=config["azure_available"],
                )
                print(f"DEBUG TERMINAL: audio OK emotion={audio_result.get('predicted_emotion')} conf={audio_result.get('confidence'):.2f}", flush=True)
                status.update(label="Audio analisado", state="complete")

        print("DEBUG TERMINAL: renderizando resultados", flush=True)
        st.markdown("---")
        st.header("Resultados")
        col_a, col_b = st.columns(2)
        with col_a:
            if video_result:
                render_video_results(video_result)
        with col_b:
            if audio_result:
                render_audio_results(audio_result)

        print("DEBUG TERMINAL: chamando synthesize LLM", flush=True)
        st.markdown("---")
        st.header("Parecer clinico")
        with st.spinner("Consolidando analise..."):
            synthesis = multimodal_orchestrator.synthesize(
                video_result=video_result,
                audio_result=audio_result,
                consultation_type=config["consultation_type"],
                patient_id=config["patient_id"],
            )
        print("DEBUG TERMINAL: synthesize OK", flush=True)
        st.info(synthesis["report"])

    except Exception:
        import traceback
        st.error(f"```\n{traceback.format_exc()}\n```")

    triggered = alerts.evaluate(
        video_result=video_result,
        audio_result=audio_result,
        alert_conf_threshold=config["alert_confidence"],
    )
    if triggered:
        st.error("Alertas disparados:")
        for a in triggered:
            st.markdown(f"- {a}")

    st.markdown("---")
    st.subheader("Validacao medica")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Confirmar parecer", use_container_width=True):
            logger.info("parecer_confirmado", extra={"patient_id": config["patient_id"]})
            st.success("Parecer registrado.")
    with c2:
        if st.button("Solicitar revisao", use_container_width=True):
            logger.warning("revisao_solicitada", extra={"patient_id": config["patient_id"]})
            st.warning("Caso encaminhado para segunda opiniao.")
    with c3:
        if st.button("Descartar analise", use_container_width=True):
            logger.warning("analise_descartada", extra={"patient_id": config["patient_id"]})
            st.error("Analise descartada.")


if __name__ == "__main__":
    main()
