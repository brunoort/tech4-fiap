"""Verifica dependencias e modelos do setup."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'OK' if ok else 'FAIL'}] {label}{(' - ' + detail) if detail else ''}")
    return ok


def main() -> int:
    print("Validacao do setup")
    print("-" * 40)
    failed = []

    print("\n[1/4] Dependencias...")
    try:
        import streamlit  # noqa
        import ultralytics  # noqa
        import librosa  # noqa
        import sklearn  # noqa
        import openai  # noqa
        check("dependencias", True)
    except ImportError as e:
        failed.append(check("dependencias", False, str(e)))

    print("\n[2/4] Modelos...")
    paths = {
        "YOLOv8": ROOT / "models" / "vision_endometriosis_v1.pt",
        "Random Forest": ROOT / "models" / "voice_emotion_feminine_v1.pkl",
        "Scaler": ROOT / "models" / "voice_scaler.pkl",
    }
    for label, path in paths.items():
        ok = path.exists()
        check(label, ok, path.name if ok else "ausente")
        if not ok:
            failed.append(label)

    print("\n[3/4] Carregando YOLO...")
    try:
        from app.modules.video_analysis import load_model
        m = load_model(str(ROOT / "models" / "vision_endometriosis_v1.pt"))
        check("YOLO", True, f"classes={m.names}")
    except Exception as e:
        failed.append(check("YOLO", False, str(e)))

    print("\n[4/4] Carregando modelo de voz...")
    try:
        from app.modules.audio_analysis import load_voice_model
        m, _ = load_voice_model(
            str(ROOT / "models" / "voice_emotion_feminine_v1.pkl"),
            str(ROOT / "models" / "voice_scaler.pkl"),
        )
        check("voz", True, f"classes={list(m.classes_)}")
    except Exception as e:
        failed.append(check("voz", False, str(e)))

    print("-" * 40)
    if failed:
        print(f"{len(failed)} problema(s).")
        return 1
    print("OK. Proximo: streamlit run app/main.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
