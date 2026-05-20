"""Analise de video com YOLOv8."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Callable

import cv2
from ultralytics import YOLO


def load_model(model_path: str | None = None) -> YOLO:
    if model_path is None:
        model_path = os.getenv("MODEL_VISION_PATH", "models/vision_endometriosis_v1.pt")
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Modelo nao encontrado: {model_path}")
    return YOLO(model_path)


def process_video(
    video_path: str,
    conf_threshold: float = 0.50,
    progress_callback: Callable[[float], None] | None = None,
    frame_skip: int = 5,
) -> dict:
    """Processa o video frame a frame e agrega metricas."""
    model = load_model()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Nao foi possivel abrir o video: {video_path}")

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    total_processed = 0
    positives_count = 0
    max_conf = 0.0
    evidence_frame = None
    detections_per_class: dict[str, int] = {}

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_skip != 0:
            frame_idx += 1
            continue

        total_processed += 1
        results = model.predict(frame, conf=conf_threshold, verbose=False)
        res = results[0]

        if len(res.boxes) > 0:
            positives_count += 1
            for box in res.boxes:
                conf = float(box.conf[0])
                class_name = model.names[int(box.cls[0])]
                detections_per_class[class_name] = detections_per_class.get(class_name, 0) + 1
                if conf > max_conf:
                    max_conf = conf
                    evidence_frame = res.plot()

        if progress_callback and total_video_frames > 0:
            progress_callback(min(1.0, frame_idx / total_video_frames))

        frame_idx += 1

    cap.release()

    evidence_path = None
    if evidence_frame is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        cv2.imwrite(tmp.name, evidence_frame)
        evidence_path = tmp.name

    return {
        "total_frames": total_processed,
        "positives_count": positives_count,
        "positive_ratio": positives_count / max(total_processed, 1),
        "max_confidence": max_conf,
        "evidence_frame_path": evidence_path,
        "detections_per_class": detections_per_class,
    }


def process_image(image_path: str, conf_threshold: float = 0.50) -> dict:
    """Roda inferencia em uma imagem isolada."""
    model = load_model()
    results = model.predict(image_path, conf=conf_threshold, verbose=False)
    res = results[0]

    detections = []
    for box in res.boxes:
        detections.append({
            "class": model.names[int(box.cls[0])],
            "confidence": float(box.conf[0]),
            "bbox_xywh": box.xywh[0].tolist(),
        })
    return {"detections": detections, "num_detections": len(detections)}
