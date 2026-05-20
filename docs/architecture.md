# Arquitetura — Plataforma Multimodal Saúde da Mulher

## 1. Visão de alto nível

A solução é uma aplicação **Streamlit** que orquestra três modalidades de dados
clínicos (vídeo, áudio, texto) por meio de modelos locais especializados e
serviços gerenciados em nuvem (Azure OpenAI).

```
┌────────────────────────────────────────────────────────────────┐
│                  CAMADA DE APRESENTAÇÃO                        │
│  Streamlit (app/main.py)                                       │
│  ├─ Sidebar: contexto clínico + thresholds                     │
│  ├─ Upload vídeo + áudio                                       │
│  ├─ Painel de resultados multimodais                           │
│  ├─ Parecer GPT-4o                                             │
│  └─ Human-in-the-Loop (validação médica)                       │
└────────────────────────────────────────────────────────────────┘
                                │
┌────────────────────────────────────────────────────────────────┐
│                  CAMADA DE ANÁLISE                             │
│  app/modules/                                                  │
│  ├─ video_analysis.py    → YOLOv8 (Ultralytics) + OpenCV       │
│  ├─ audio_analysis.py    → librosa + Random Forest + Whisper   │
│  ├─ multimodal_orchestrator.py → prompt + GPT-4o               │
│  ├─ azure_integration.py → cliente AzureOpenAI                 │
│  └─ alerts.py            → thresholds + alertas                │
└────────────────────────────────────────────────────────────────┘
                                │
┌────────────────────────────────────────────────────────────────┐
│                  CAMADA DE NUVEM (OpenAI)                      │
└────────────────────────────────────────────────────────────────┘
                                │
┌────────────────────────────────────────────────────────────────┐
│                  CAMADA DE GOVERNANÇA                          │
│  ├─ app/utils/logger.py  → logs de auditoria estruturados      │
│  ├─ HITL                 → validação médica obrigatória        │
│  └─ Thresholds           → controlados por .env / sidebar      │
└────────────────────────────────────────────────────────────────┘
```

## 2. Fluxo de dados — Análise multimodal

1. **Upload:** profissional de saúde envia vídeo (laparoscopia/consulta) +
   áudio da consulta pela interface Streamlit.
2. **Processamento de vídeo (`video_analysis.process_video`):**
    - Loop frame-a-frame com `cv2.VideoCapture` (com `frame_skip` para performance).
    - Inferência YOLOv8 por frame (`model.predict`).
    - Agregação: `total_frames`, `positives_count`, `max_confidence`,
      `evidence_frame` (frame com maior confiança).
3. **Processamento de áudio (`audio_analysis.process_audio`):**
    - Extração de 180 features (MFCC + Chroma + Mel) via `librosa`.
    - Inferência Random Forest → distribuição de probabilidades por emoção.
    - Transcrição via **Whisper** (Azure OpenAI Speech-to-Text).
4. **Orquestração (`multimodal_orchestrator.synthesize`):**
    - Prompt estruturado com system message clínico e dados objetivos.
    - Chamada GPT-4o (Azure OpenAI) com `temperature=0.3`.
    - Retorna parecer humanizado em 4 parágrafos.
5. **Avaliação de alertas (`alerts.evaluate`):**
    - Compara métricas contra thresholds.
    - Dispara mensagens contextuais (endometriose, depressão, ansiedade).
6. **HITL:**
    - Médico valida com 3 botões: Confirmar / Revisar / Descartar.
    - Cada ação gera log de auditoria.

## 3. Modelos por modalidade

| Modalidade | Modelo | Tipo | Dataset de treino | Acurácia |
|------------|--------|------|--------|---------|
| Vídeo | `vision_endometriosis_v1.pt` | YOLOv8n (object detection) | [Endometriosis Kaggle (Murillo)](https://www.kaggle.com/datasets/dayanamurillog/dataset-endometriosis-and-non-endometriosis) | mAP50 = 99,3% |
| Áudio (emoção) | `voice_emotion_feminine_v1.pkl` | Random Forest (180 features) | [RAVDESS (uwrfkaggler)](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio) — filtro feminino | 79,31% |
| Áudio (transcrição) | Whisper (Azure) | ASR | Pré-treinado pela OpenAI | — |
| Texto (síntese) | GPT-4o (Azure) | LLM | Pré-treinado pela OpenAI | — |

## 4. Compliance e privacidade

- **Sem persistência:** arquivos de mídia processados em memória (NamedTemporaryFile).
- **Credenciais:** todas em `.env`, nunca em código.
- **Logs:** auditoria estruturada com timestamp e patient_id (anonimizado).
- **HITL:** nenhuma decisão clínica é tomada sem validação médica.
- **Disclaimer:** a aplicação é **apoio à decisão**, não diagnóstico.

## 5. Decisões de design

| Decisão | Justificativa |
|---------|---------------|
| Random Forest (não Deep Learning) para áudio | Dataset pequeno (432 amostras); RF generaliza melhor sem overfitting. |
| YOLOv8n (não yolov8s/m/l) | Vídeo precisa de inferência rápida frame-a-frame; `n` (nano) atinge 99,3% mAP. |
| `frame_skip=5` em vídeo | Reduz 5× o tempo de processamento; suficiente para vídeos clínicos (não há mudanças bruscas). |
| GPT-4o em vez de modelo local | Síntese clínica precisa de raciocínio multimodal e conhecimento de domínio que LLMs grandes oferecem. |
| Streamlit em vez de Flask/FastAPI | Desafio acadêmico exige UI rápida; Streamlit faz o trabalho com 1/5 do código. |
