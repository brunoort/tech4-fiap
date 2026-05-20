# Relatorio tecnico - Tech Challenge Fase 4

POSTECH IADT - plataforma multimodal de IA para saude da mulher.
Este relatorio cobre o projeto inteiro: contexto, arquitetura, dados,
modelos, resultados e limitacoes.

## Links do projeto

- Repositorio Git: https://github.com/brunoort/tech4-fiap
- Video demonstrativo (YouTube): https://youtu.be/mYx9L7OvX4I

## 1. Contexto

O desafio da Fase 4 pediu uma solucao multimodal (video, audio, texto)
para identificar sinais precoces de risco em saude da mulher. O
sistema precisa atender no minimo duas funcionalidades (video, audio,
sinais vitais ou integracao cloud) e tres objetivos (saude materna,
violencia, bem-estar psicologico, cloud, anomalias em tempo real).

O que entreguei: analise de video com YOLOv8 customizado, analise de
audio com Random Forest, integracao com Azure OpenAI (GPT-4o),
deteccao de anomalias com alertas contextuais e camada
Human-in-the-Loop.

## 2. Arquitetura

O app e um Streamlit que orquestra quatro camadas:

A **camada de apresentacao** e o proprio `main.py`: sidebar com
contexto da consulta, uploaders de video e audio, painel de resultados
em duas colunas, parecer do LLM e botoes HITL.

A **camada de analise** sao os modulos em `app/modules/`. `video_analysis`
processa frame a frame com OpenCV e YOLOv8. `audio_analysis` extrai
features acusticas com librosa e roda o Random Forest treinado.
`multimodal_orchestrator` consolida tudo num prompt e chama o LLM.
`alerts` avalia thresholds.

A **camada de nuvem** e a integracao com Azure OpenAI / AI Foundry via
`azure_integration.py`. O cliente e singleton (`@lru_cache`) e suporta
fallback para OpenAI direto.

A **camada de governanca** sao os logs estruturados de
`app/utils/logger.py` (timestamp, patient_id, evento) e a obrigacao do
HITL na UI - nenhuma decisao acontece sem o medico clicar.

## 3. Datasets

### Video

Dataset de Dayana Murillo no Kaggle:
https://www.kaggle.com/datasets/dayanamurillog/dataset-endometriosis-and-non-endometriosis

~66 MB com imagens de laparoscopia em duas classes (`endometriosis`,
`no_endometriosis`). Split 80/20 estratificado gerado dinamicamente no
notebook.

### Audio

RAVDESS:
https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio

24 atores em ingles norte-americano com 8 emocoes. Filtrei apenas
atrizes (atores pares) e quatro emocoes clinicas relevantes:

- `01` neutral, `02` calm -> neutral
- `04` sad -> sad (proxy para depressao pos-parto)
- `05` angry -> angry (proxy para irritabilidade)
- `06` fearful -> fearful (proxy para ansiedade / trauma)

Total: 432 audios femininos.

Como complemento (no roadmap para retreino), TESS:
https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess

### Limitacao conhecida

Nao existe dataset publico especifico de depressao pos-parto ou
violencia domestica no Kaggle. A abordagem usual na literatura -
emocoes proxy + interpretacao contextual pelo LLM - foi a que adotei.

## 4. Treino - YOLOv8

Notebook: `jupyter/train-yolo.ipynb`.

O dataset original organiza imagens por classe (uma pasta por
classe). YOLOv8 espera diretorios separados de `images/` e `labels/`,
entao o notebook:

1. Baixa via `kagglehub.dataset_download(...)`.
2. Cria a estrutura YOLO e faz split 80/20.
3. Gera labels sinteticos cobrindo a imagem inteira (`class 0.5 0.5
   1.0 1.0`). Funciona como pseudo-classificacao porque o dataset e
   binario por imagem.
4. Treina:

```python
model = YOLO('yolov8n.pt')
model.train(data='data.yaml', epochs=50, imgsz=640, device='mps')
```

Hiperparametros: YOLOv8 nano (3.2M params, ~6 MB), 50 epocas, batch 16,
imgsz 640, AdamW. Treinei em Apple Silicon (`mps`).

### Resultados

| Metrica | Valor |
|---------|-------|
| mAP50 | 0.993 |
| Precision | 0.970 |
| Recall | 0.983 |
| F1 | 0.99 |

A curva F1 mostra threshold otimo entre 0.40 e 0.50 - valor que uso
no app por padrao. Sem sinais de overfitting (curvas de treino e
validacao acompanham). Modelo salvo em
`models/vision_endometriosis_v1.pt`.

## 5. Treino - Random Forest (audio)

Notebook: `jupyter/train-speech-emotion-recognition.ipynb`.

### Features

Para cada audio extraio 180 features com librosa:

```python
y, sr = librosa.load(audio_path, res_type='kaiser_fast')
mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
stft = np.abs(librosa.stft(y))
chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)
return np.hstack((mfccs, chroma, mel))
```

40 MFCC (timbre) + 12 Chroma (entonacao) + 128 Mel (intensidade).
A media temporal converte a sequencia num vetor fixo, necessario para
o Random Forest.

### Pipeline

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
model = RandomForestClassifier(
    n_estimators=600, max_depth=10, min_samples_leaf=5, random_state=42,
)
model.fit(X_train_scaled, y_train)
```

Random Forest com profundidade limitada (max_depth=10) para evitar
overfitting num dataset pequeno. Stratify preserva a distribuicao de
emocoes. O scaler precisa ser persistido junto com o modelo - sem
ele a inferencia falha silenciosamente.

### Resultados

Acuracia global 79.31%. Por classe:

| Emocao | Precision | Recall | F1 | N |
|--------|-----------|--------|-----|----|
| angry | 0.89 | 0.89 | 0.89 | 19 |
| fearful | 0.89 | 0.84 | 0.86 | 19 |
| neutral | 0.71 | 1.00 | 0.83 | 29 |
| sad | 0.78 | 0.35 | 0.48 | 20 |

O recall de `sad` baixo (35%) e o ponto fraco conhecido - como `sad`
e `neutral` tem baixa ativacao vocal similar, o RF confunde os dois.
Combinar com TESS no retreino e a mitigacao planejada.

## 6. Inferencia

### Video

`video_analysis.process_video` abre o arquivo com OpenCV e itera com
`frame_skip=5` (1 a cada 5 frames). Para cada frame mantido, roda o
YOLO com `model.predict(conf=threshold)`. Agrega:

- total_frames processados
- positives_count (frames com >=1 deteccao)
- max_confidence (maior probabilidade vista)
- evidence_frame_path (JPG do frame de maior confianca com bbox)
- detections_per_class (contagem por classe)

O `frame_skip` reduz custo em 80% sem perder eventos clinicos -
videos medicos nao tem mudancas bruscas.

### Audio

`audio_analysis.predict_emotion`:

1. Carrega modelo + scaler com joblib.
2. Extrai 180 features.
3. Aplica `scaler.transform`.
4. Chama `model.predict_proba` para a distribuicao completa.
5. Marca `uncertain=True` se confianca < 0.60.

`transcribe_audio` (opcional, depende de quota) chama Whisper via
Azure ou OpenAI direto. Se a cota Azure nao inclui Whisper, fica
desabilitado por padrao.

## 7. Sintese clinica (LLM)

`multimodal_orchestrator.synthesize` monta um prompt estruturado com:

- Contexto da consulta (vem da sidebar)
- Achados de video (frames, positives, max_conf, classes)
- Achados de audio (emocao predominante, distribuicao, transcricao)
- Pedido explicito de estrutura: sintese, hipoteses, proximos passos,
  alertas.

E injeta um system prompt com seis regras: nunca diagnosticar, sempre
indicar proximos passos, sinalizar violencia, sem alarmismo, limite
de 4 paragrafos.

A chamada usa `temperature=0.3` (determinismo) e `max_tokens=1200`.
O modelo configurado e o GPT-4o (deployment no Azure OpenAI).

## 8. Alertas

`alerts.evaluate` aplica regras de threshold:

- Video: max_conf >= 0.70 dispara "alta probabilidade de
  endometriose"; positive_ratio > 30% dispara "persistencia de
  achados".
- Audio: emocao em (sad, fearful) com conf > 0.70 dispara alertas
  contextuais (depressao, ansiedade/violencia); angry com conf >
  0.70 dispara alerta de irritabilidade.

Threshold de alerta (0.70) e mais alto que o de deteccao (0.50) - de
proposito. Alta especificidade evita fadiga de alarme.

## 9. HITL e auditoria

A interface tem tres botoes apos o parecer: confirmar, solicitar
revisao, descartar. Cada acao gera um evento de auditoria. Eventos
instrumentados:

- `consulta_iniciada`
- `sintese_iniciada`
- `alertas_disparados`
- `parecer_confirmado`
- `revisao_solicitada`
- `analise_descartada`

Logs vao para stdout em desenvolvimento; em producao iriam para Azure
Monitor ou ELK.

## 10. Limitacoes

**Cross-lingual.** RAVDESS e em ingles. O app infere sobre pt-BR. A
prosodia e diferente (brasileiro e mais anasalado). Mitigo com
Whisper para transcricao em pt-BR e HITL obrigatorio.

**Recall baixo de sad.** 35%. A natureza do dataset (so 432
amostras) e a sobreposicao acustica entre tristeza e neutralidade
torcem esse numero. Roadmap: retreinar com RAVDESS + TESS.

**Bbox sintetico.** O dataset de video original e de imagens
estaticas, sem mascaras finas. O label cobre a imagem inteira -
classifica mas nao localiza com precisao a lesao.

**Emocoes proxy.** Sad nao e diagnostico de depressao, fearful nao
e diagnostico de trauma. A interpretacao contextual fica com o LLM
e com o medico.

## 11. Compliance

- Credenciais em `.env` (gitignored). Template `.env.example` apenas
  com placeholders.
- Sem persistencia: arquivos em `NamedTemporaryFile`, removidos pelo
  OS no fim do processo.
- Logs estruturados com patient_id anonimizado.
- HITL obrigatorio - sistema nao opera autonomamente.
- Disclaimer explicito no topo da UI.

## 12. Roadmap

Curto prazo: retreinar RF com RAVDESS + TESS (de 432 para ~3200
amostras femininas), implementar `send_webhook` real para
Slack/Teams.

Medio prazo: migrar audio para wav2vec2-XLS-R (multilingual),
validacao cruzada do YOLO com GLENDA, fine-tuning do LLM com
pareceres anotados.

Longo prazo: integracao FHIR via Azure Health Data Services,
compliance HIPAA + LGPD + SOC 2.

## 13. Referencias

Bibliotecas:
- Ultralytics YOLOv8: https://docs.ultralytics.com
- librosa: https://librosa.org/doc/latest
- scikit-learn: https://scikit-learn.org/stable/
- Streamlit: https://docs.streamlit.io
- Azure OpenAI: https://learn.microsoft.com/azure/ai-services/openai/

Papers:
- Livingstone, S. R., & Russo, F. A. (2018). RAVDESS. PLoS ONE 13(5).
  https://doi.org/10.1371/journal.pone.0196391
- Leibetseder et al. (2020). GLENDA.
