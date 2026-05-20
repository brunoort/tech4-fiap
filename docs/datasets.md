# Datasets utilizados — Tech Challenge Fase 4

## 1. Dataset principal — Análise de Vídeo (YOLOv8)

### 1.1. Dataset Endometriosis and Non-Endometriosis (Kaggle)

- **URL oficial:** https://www.kaggle.com/datasets/dayanamurillog/dataset-endometriosis-and-non-endometriosis
- **Autor:** Dayana Murillo
- **Conteúdo:** Imagens de laparoscopia organizadas em duas classes:
  - `endometriosis` (lesões positivas)
  - `no_endometriosis` (tecido saudável)

## 2. Dataset principal — Análise de Áudio (Random Forest + librosa)

### 2.1. RAVDESS Emotional Speech Audio (Kaggle)

- **URL oficial:** https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
- **Autor:** Steven R. Livingstone & Frank A. Russo (paper original) /
  Kaggle uploader: uwrfkaggler
- **Tamanho:** ~24 GB (versão completa) — usamos apenas o subset feminino.
- **Conteúdo:** 24 atores profissionais (12 mulheres, 12 homens) em inglês
  norte-americano, 8 emoções (neutral, calm, happy, sad, angry, fearful,
  disgust, surprised).
- **Filtro aplicado:** somente atrizes (atores pares, ID par) e emoções
  relevantes ao contexto clínico (saúde mental feminina):
  - `01` neutral → mapeado para **neutral**
  - `02` calm   → mapeado para **neutral**
  - `04` sad    → mapeado para **sad** (proxy para depressão pós-parto)
  - `05` angry  → mapeado para **angry** (proxy para irritabilidade hormonal)
  - `06` fearful → mapeado para **fearful** (proxy para ansiedade / trauma)

- **Features extraídas:** 180 dimensões (40 MFCC + 12 Chroma + 128 Mel) via
  biblioteca `librosa`.
- **Métricas alcançadas:** Acurácia global = **79,31%** | F1 (angry) = 0.89 |
  F1 (fearful) = 0.86 | F1 (neutral) = 0.83 | F1 (sad) = 0.48.
