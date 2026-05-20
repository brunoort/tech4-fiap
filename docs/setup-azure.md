# Configuracao do LLM (Azure OpenAI)

O projeto usa GPT-4o via Azure OpenAI Service para a sintese clinica
e Whisper (mesmo recurso) para a transcricao de audio. Tambem suporta
OpenAI direto como fallback. Sem credenciais, o app roda em modo
offline (Random Forest e YOLO funcionam, parecer fica indisponivel).

## `.env` minimo

```
AZURE_OPENAI_API_KEY=<sua_key>
AZURE_OPENAI_ENDPOINT=https://<seu-recurso>.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-15-preview
AZURE_OPENAI_GPT_DEPLOYMENT=gpt-4o
AZURE_OPENAI_WHISPER_DEPLOYMENT=whisper
```

## Onde achar as credenciais

No portal Azure (https://portal.azure.com) -> seu recurso Azure
OpenAI -> aba "Keys and Endpoint":

- copie a Key 1 para `AZURE_OPENAI_API_KEY`
- copie o Endpoint para `AZURE_OPENAI_ENDPOINT`

Atencao: o `.env` real nunca deve ser versionado (esta no `.gitignore`).
Use o `.env.example` apenas como template.

## Onde verificar os deployments

No mesmo portal -> "Model deployments" (ou Azure AI Studio ->
Deployments). Confirme que existem dois deployments com os nomes
exatos `gpt-4o` e `whisper`. Se o nome for diferente (ex: `gpt4o-prod`),
ajuste no `.env`.

O Whisper precisa ser publicado em uma regiao que suporta o modelo
(eastus, eastus2, northcentralus, southcentralus, westeurope tem
suporte na maioria das versoes da API).

## Validar

```bash
python tests/test_azure_integration.py
```

O script testa em 4 passos: credenciais, instanciacao do cliente,
chat completion no GPT-4o e Whisper opcional. Se algum passo falhar,
o script imprime as causas mais provaveis (nome do deployment errado,
modelo nao publicado, quota esgotada, etc).

## Fallback para OpenAI direto

Se preferir usar OpenAI direto em vez de Azure, basta deixar o bloco
Azure comentado e configurar so a OpenAI:

```
OPENAI_API_KEY=sk-...
```

O cliente em `app/modules/azure_integration.py` detecta automaticamente
qual backend usar.

## Habilitar transcricao Whisper

Por padrao a transcricao esta desligada em `main.py`
(`use_whisper=False`). Para reabilitar, mude para
`use_whisper=True` na chamada de `audio_analysis.process_audio`.

Se nao houver cota de Whisper na sua assinatura Azure, da pra usar
alternativas locais:

- `openai-whisper` (CPU): `pip install openai-whisper`. Modelo `tiny`
  ou `base` roda em poucos segundos por audio.
- `faster-whisper`: ~4x mais rapido que o oficial.

A funcao `audio_analysis.transcribe_audio` esta isolada - basta
trocar a implementacao interna sem mexer no resto.
