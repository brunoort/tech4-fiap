"""Analise de audio: emocao (Random Forest) + transcricao (Whisper)."""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import librosa
import numpy as np

from app.modules import azure_integration


def load_voice_model(model_path: str | None = None, scaler_path: str | None = None):
    if model_path is None:
        model_path = os.getenv("MODEL_VOICE_PATH", "models/voice_emotion_feminine_v1.pkl")
    if scaler_path is None:
        scaler_path = os.getenv("MODEL_VOICE_SCALER_PATH", "models/voice_scaler.pkl")

    for p in (model_path, scaler_path):
        if not Path(p).exists():
            raise FileNotFoundError(f"Arquivo {p} nao encontrado.")

    return joblib.load(model_path), joblib.load(scaler_path)


def extract_features(audio_path: str) -> np.ndarray:
    """Extrai 180 features: 40 MFCC + 12 Chroma + 128 Mel."""
    y, sr = librosa.load(audio_path, res_type="kaiser_fast")

    mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    stft = np.abs(librosa.stft(y))
    chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)

    return np.hstack((mfccs, chroma, mel))


def predict_emotion(audio_path: str) -> dict:
    model, scaler = load_voice_model()
    features = extract_features(audio_path)
    features_scaled = scaler.transform(features.reshape(1, -1))
    probs = model.predict_proba(features_scaled)[0]

    emotion_probs = {str(cls): float(p) for cls, p in zip(model.classes_, probs)}
    predicted = max(emotion_probs, key=emotion_probs.get)
    max_p = emotion_probs[predicted]

    return {
        "emotion_probabilities": emotion_probs,
        "predicted_emotion": predicted,
        "confidence": max_p,
        "uncertain": max_p < float(os.getenv("EMOTION_UNCERTAINTY_THRESHOLD", 0.60)),
    }


def transcribe_audio(audio_path: str) -> str:
    client = azure_integration.get_openai_client()
    if client is None:
        return "(transcricao indisponivel)"

    default_model = "whisper" if azure_integration.check_azure_credentials() else "whisper-1"
    deployment = os.getenv("AZURE_OPENAI_WHISPER_DEPLOYMENT", default_model)

    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model=deployment, file=f, language="pt",
        )
    return response.text


def process_audio(audio_path: str, use_whisper: bool = False) -> dict:
    """Pipeline completo: emocao + transcricao (opcional)."""
    emotion_result = predict_emotion(audio_path)

    transcript = None
    if use_whisper:
        try:
            transcript = transcribe_audio(audio_path)
        except Exception as e:
            transcript = f"(erro na transcricao: {e})"

    return {**emotion_result, "transcript": transcript}
