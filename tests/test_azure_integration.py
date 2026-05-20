"""Teste de conectividade com Azure OpenAI / AI Foundry."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'OK' if ok else 'FAIL'}] {label}{(' - ' + detail) if detail else ''}")
    return ok


def main() -> int:
    print("Teste de integracao Azure")
    print("-" * 40)

    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    gpt_deployment = os.getenv("AZURE_OPENAI_GPT_DEPLOYMENT", "gpt-4o")
    whisper_deployment = os.getenv("AZURE_OPENAI_WHISPER_DEPLOYMENT", "whisper")

    print("\n[1/4] Credenciais...")
    if not check("AZURE_OPENAI_API_KEY", bool(api_key),
                 f"{api_key[:8]}...{api_key[-4:]}" if api_key else "ausente"):
        return 1
    if not check("AZURE_OPENAI_ENDPOINT", bool(endpoint), endpoint or "ausente"):
        return 1
    check("API version", True, api_version)
    check("GPT deployment", True, gpt_deployment)

    print("\n[2/4] Cliente...")
    try:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )
        check("AzureOpenAI", True)
    except Exception as e:
        check("AzureOpenAI", False, f"{type(e).__name__}: {e}")
        return 1

    print(f"\n[3/4] Chat completion ('{gpt_deployment}')...")
    try:
        resp = client.chat.completions.create(
            model=gpt_deployment,
            messages=[
                {"role": "system", "content": "Voce e um assistente clinico conciso."},
                {"role": "user", "content": "Em UMA frase: o que e endometriose?"},
            ],
            temperature=0.3,
            max_tokens=120,
        )
        msg = resp.choices[0].message.content
        check("chat", True)
        print(f"     Resposta: {msg.strip()}")
        if resp.usage:
            print(f"     Tokens: {resp.usage.total_tokens}")
    except Exception as e:
        check("chat", False, f"{type(e).__name__}: {e}")
        print("\n     Possiveis causas:")
        print("     - Nome do deployment errado (sensivel a caso e pontos)")
        print("     - Endpoint errado (Foundry pode usar URL diferente)")
        print("     - API version incompativel (tente 2024-08-01-preview)")
        print("     - Quota esgotada ou modelo nao publicado")
        return 1

    print(f"\n[4/4] Whisper ('{whisper_deployment}') - opcional...")
    sample_wav = ROOT / "data" / "sample.wav"
    if not sample_wav.exists():
        check("whisper", True, "pulado (sem sample.wav)")
    else:
        try:
            with open(sample_wav, "rb") as f:
                tr = client.audio.transcriptions.create(
                    model=whisper_deployment, file=f, language="pt",
                )
            check("whisper", True)
            print(f"     Transcricao: {tr.text.strip()[:200]}")
        except Exception as e:
            check("whisper", False, f"{type(e).__name__}: {e}")
            print("     (esperado se nao houver quota - app cai pra modo offline)")

    print("-" * 40)
    print("Integracao validada. Proximo: streamlit run app/main.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
