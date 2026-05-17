"""
LLM Router — Ollama Cloud default, plus OpenAI, Anthropic, Groq,
DeepSeek, Google Gemini, and local Ollama.
 
Default:  Ollama Cloud  (https://ollama.com/v1)
          Model:        gemma4:12b-cloud
          Auth:         OLLAMA_API_KEY  (free key at ollama.com/settings/keys)
 
Ollama Cloud uses the OpenAI-compatible /v1 endpoint with Bearer auth.
Local Ollama (http://localhost:11434) uses ChatOllama with no key.
"""
from __future__ import annotations
import os
from typing import Optional
from langchain_core.language_models.chat_models import BaseChatModel
 
 
# ── Ollama Cloud constants ────────────────────────────────────────────────────
OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"
OLLAMA_LOCAL_BASE_URL = os.getenv("OLLAMA_LOCAL_URL", "http://localhost:11434")
 
DEFAULT_PROVIDER = "ollama_cloud"
DEFAULT_MODEL    = "gemma4:12b-cloud"
 
# ── Per-provider defaults ─────────────────────────────────────────────────────
PROVIDER_DEFAULTS: dict[str, dict] = {
    "ollama_cloud": {
        "model":    DEFAULT_MODEL,
        "base_url": OLLAMA_CLOUD_BASE_URL,
        "temperature": 0.1,
    },
    "ollama_local": {
        "model":    "llama3.2",
        "base_url": OLLAMA_LOCAL_BASE_URL,
        "temperature": 0.1,
    },
    "gemini": {
        "model":    "gemini-1.5-flash",
        "temperature": 0.1,
    },
    "openai": {
        "model":    "gpt-4o-mini",
        "temperature": 0.1,
    },
    "anthropic": {
        "model":    "claude-3-haiku-20240307",
        "temperature": 0.1,
    },
    "groq": {
        "model":    "llama-3.1-70b-versatile",
        "temperature": 0.1,
    },
    "deepseek": {
        "model":    "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "temperature": 0.1,
    },
}
 
# ── Known model lists shown in the Settings UI ────────────────────────────────
PROVIDER_MODELS: dict[str, list[str]] = {
    "ollama_cloud": [
        "gemma4:12b-cloud",          # ← default (free tier)
        "gemma4:31b-cloud",
        "gemma3:27b",
        "gemini-3-flash-preview",
        "gemini-3-pro-preview",
        "deepseek-v3.2",
        "deepseek-v3.1:671b",
        "qwen3-next:80b",
        "qwen3-coder:480b",
        "gpt-oss:120b",
        "gpt-oss:20b",
        "kimi-k2:1t",
        "mistral-large-3:675b",
        "devstral-2:123b",
    ],
    "ollama_local": [
        "llama3.2",
        "llama3.1",
        "mistral",
        "phi3",
        "qwen2.5",
        "deepseek-r1",
        "gemma3:4b",
        "gemma3:12b",
    ],
    "gemini": [
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-2.0-flash",
    ],
    "openai": [
        "gpt-4o-mini",
        "gpt-4o",
        "gpt-4-turbo",
        "gpt-4.1",
    ],
    "anthropic": [
        "claude-3-haiku-20240307",
        "claude-3-sonnet-20240229",
        "claude-3-5-sonnet-20241022",
        "claude-opus-4-5",
    ],
    "groq": [
        "llama-3.1-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ],
    "deepseek": [
        "deepseek-chat",
        "deepseek-reasoner",
    ],
}
 
# Providers that require an API key
PROVIDERS_NEEDING_KEY = {"ollama_cloud", "gemini", "openai", "anthropic", "groq", "deepseek"}
 
 
def get_llm(model_config: Optional[dict] = None) -> BaseChatModel:
    """
    Return a LangChain chat model based on model_config dict.
 
    model_config keys:
        provider   : "ollama_cloud" | "ollama_local" | "gemini" | "openai" |
                     "anthropic" | "groq" | "deepseek"
        api_key    : str  (required for ollama_cloud; not needed for ollama_local)
        model      : str  (overrides default)
        base_url   : str  (override for ollama_local / deepseek)
        temperature: float
    """
    if model_config is None:
        model_config = {}
 
    provider    = model_config.get("provider", DEFAULT_PROVIDER).lower()
    defaults    = PROVIDER_DEFAULTS.get(provider, {})
    model_name  = model_config.get("model") or defaults.get("model", "")
    temperature = float(model_config.get("temperature", defaults.get("temperature", 0.1)))
    api_key     = model_config.get("api_key") or ""
 
    # ── Ollama Cloud (OpenAI-compatible, Bearer auth) ─────────────────────────
    if provider == "ollama_cloud":
        from langchain_openai import ChatOpenAI
        key = api_key or os.getenv("OLLAMA_API_KEY", "")
        if not key:
            raise ValueError(
                "Ollama Cloud requires an API key.\n"
                "Get a free key at: https://ollama.com/settings/keys\n"
                "Then paste it in ⚙️ Settings or set OLLAMA_API_KEY in .env"
            )
        return ChatOpenAI(
            model=model_name,
            api_key=key,
            base_url=OLLAMA_CLOUD_BASE_URL,
            temperature=temperature,
        )
 
    # ── Local Ollama (no auth required) ──────────────────────────────────────
    elif provider == "ollama_local":
        from langchain_ollama import ChatOllama
        base_url = (
            model_config.get("base_url")
            or os.getenv("OLLAMA_LOCAL_URL", OLLAMA_LOCAL_BASE_URL)
        )
        return ChatOllama(model=model_name, base_url=base_url, temperature=temperature)
 
    # ── Google Gemini ─────────────────────────────────────────────────────────
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        key = api_key or os.getenv("GOOGLE_API_KEY", "")
        if not key:
            raise ValueError(
                "Google API key required for Gemini.\n"
                "Get a free key at: https://aistudio.google.com/\n"
                "Then paste it in ⚙️ Settings or set GOOGLE_API_KEY in .env"
            )
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=key,
            temperature=temperature,
            convert_system_message_to_human=True,
        )
 
    # ── OpenAI ────────────────────────────────────────────────────────────────
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("OpenAI API key required. Paste it in ⚙️ Settings.")
        return ChatOpenAI(model=model_name, api_key=key, temperature=temperature)
 
    # ── Anthropic ─────────────────────────────────────────────────────────────
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        if not key:
            raise ValueError("Anthropic API key required. Paste it in ⚙️ Settings.")
        return ChatAnthropic(model=model_name, api_key=key, temperature=temperature)
 
    # ── Groq ──────────────────────────────────────────────────────────────────
    elif provider == "groq":
        from langchain_groq import ChatGroq
        key = api_key or os.getenv("GROQ_API_KEY", "")
        if not key:
            raise ValueError("Groq API key required. Paste it in ⚙️ Settings.")
        return ChatGroq(model=model_name, api_key=key, temperature=temperature)
 
    # ── DeepSeek (OpenAI-compatible) ──────────────────────────────────────────
    elif provider == "deepseek":
        from langchain_openai import ChatOpenAI
        key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        if not key:
            raise ValueError("DeepSeek API key required. Paste it in ⚙️ Settings.")
        base_url = model_config.get("base_url") or defaults["base_url"]
        return ChatOpenAI(
            model=model_name,
            api_key=key,
            base_url=base_url,
            temperature=temperature,
        )
 
    else:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            f"Choose from: {list(PROVIDER_DEFAULTS.keys())}"
        )
 
 
def call_llm(prompt: str, model_config: Optional[dict] = None, system: str = "") -> str:
    """Convenience wrapper — returns plain string response."""
    from langchain_core.messages import HumanMessage, SystemMessage
 
    llm = get_llm(model_config)
    messages = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=prompt))
 
    try:
        response = llm.invoke(messages)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        provider = (model_config or {}).get("provider", DEFAULT_PROVIDER)
        raise RuntimeError(f"LLM call failed ({provider}): {e}") from e