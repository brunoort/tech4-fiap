"""Cliente Azure OpenAI / OpenAI."""
from __future__ import annotations

import os
from functools import lru_cache

from openai import AzureOpenAI, OpenAI


def check_azure_credentials() -> bool:
    return all(os.getenv(k) for k in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"))


def check_openai_available() -> bool:
    return check_azure_credentials() or bool(os.getenv("OPENAI_API_KEY"))


@lru_cache(maxsize=1)
def get_openai_client():
    if check_azure_credentials():
        return AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
        )
    if os.getenv("OPENAI_API_KEY"):
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return None


def chat_completion(prompt: str, system: str | None = None, temperature: float = 0.3) -> str:
    client = get_openai_client()
    if client is None:
        return "[modo offline] configure AZURE_OPENAI_API_KEY no .env."

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    deployment = os.getenv("AZURE_OPENAI_GPT_DEPLOYMENT", "gpt-4o")
    response = client.chat.completions.create(
        model=deployment,
        messages=messages,
        temperature=temperature,
        max_tokens=1200,
    )
    return response.choices[0].message.content
