# Tech Challenge Fase 4 - Saude da Mulher Multimodal

Plataforma que combina analise de video, audio e LLM para apoiar
decisoes clinicas em saude da mulher. Trabalho da POSTECH IADT
(Fase 4).

**Repositorio:** https://github.com/brunoort/tech4-fiap
**Video demo:** https://youtu.be/mYx9L7OvX4I

## O que faz

- **Video**: YOLOv8 customizado detecta endometriose em laparoscopia.
- **Audio**: Random Forest classifica emocao vocal (angry, fearful,
  neutral, sad) sobre 180 features extraidas com `librosa`.
- **LLM**: GPT-4o (Azure OpenAI) consolida os achados num parecer
  clinico humanizado em pt-BR.
- **Alertas** disparam por threshold; logs estruturados garantem
  auditoria. Validacao final passa por Human-in-the-Loop.

## Estrutura

```
tech-challenge-fase4/
  app/
    main.py                    streamlit entry point
    modules/
      video_analysis.py        YOLOv8 + OpenCV
      audio_analysis.py        librosa + RF + Whisper
      azure_integration.py     cliente Azure/OpenAI
      multimodal_orchestrator.py
      alerts.py
    utils/logger.py
  jupyter/
    train-yolo.ipynb
    train-speech-emotion-recognition.ipynb
  models/                      pesos prontos (gitignored em prod)
  docs/                        relatorio, datasets, apresentacao
  tests/                       validacao e teste de integracao
  requirements.txt
  .env.example
```

## Como rodar

```bash
python -m venv venv
venv\Scripts\activate          # windows
pip install -r requirements.txt
cp .env.example .env           # depois preencher as chaves
python tests/validate_setup.py
streamlit run app/main.py
```

## Datasets

- Video: https://www.kaggle.com/datasets/dayanamurillog/dataset-endometriosis-and-non-endometriosis
- Audio: https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio (filtro feminino)

Mais detalhes em `docs/datasets.md`.

## Configuracao do LLM

O projeto suporta dois backends via `.env`:

- Azure OpenAI / AI Foundry (preferencial): `AZURE_OPENAI_API_KEY`,
  `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_GPT_DEPLOYMENT`.
- OpenAI direto (fallback): `OPENAI_API_KEY`.

Sem nenhum dos dois, o app roda em modo offline (RF e YOLO funcionam,
o parecer fica indisponivel). Detalhes em `docs/setup-azure.md`.

## Documentos do projeto

- `docs/entregaveis-fase4.md`: resposta direta aos 3 entregaveis do PDF.
- `docs/relatorio-tecnico.md`: relatorio tecnico completo.
- `docs/datasets.md`: bases usadas com URLs.
- `docs/setup-azure.md`: configuracao do GPT-4o.
- `docs/roteiro-apresentacao.md`: roteiro do video demo.
- `docs/to-do.md`: checklist.

## Disclaimer

Esta ferramenta e apoio a decisao clinica, nao diagnostico. Nenhuma
decisao e tomada sem validacao medica.
