"""Provider-agnostic LLM factory.

Supports OpenAI (default) and Upstage Solar via OpenAI-compatible endpoint.
Provider is inferred from the model name prefix, so the rest of the codebase
stays untouched.
"""
from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

UPSTAGE_BASE_URL = "https://api.upstage.ai/v1"


def make_chat_model(model: str, temperature: float = 0.3) -> ChatOpenAI:
    """Return a ChatOpenAI client routed to the right provider.

    - Model starting with "solar" → Upstage (base_url + UPSTAGE_API_KEY).
    - Anything else → OpenAI (OPENAI_API_KEY).
    """
    if model.lower().startswith("solar"):
        api_key = os.getenv("UPSTAGE_API_KEY")
        if not api_key:
            raise RuntimeError("UPSTAGE_API_KEY is not set")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key,
            base_url=UPSTAGE_BASE_URL,
        )
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return ChatOpenAI(model=model, temperature=temperature, api_key=api_key)


def provider_of(model: str) -> str:
    return "upstage" if model.lower().startswith("solar") else "openai"
