"""Provider-agnostic LLM judge for RAGVue metrics.

Supported values for RAGVUE_JUDGE_PROVIDER:
  openai (default)   OpenAI API (OPENAI_API_KEY, optional OPENAI_BASE_URL)
  anthropic          Anthropic Claude API (ANTHROPIC_API_KEY)
  mistral            Mistral API — Ministral & Mistral Small (MISTRAL_API_KEY)
  openrouter         OpenRouter — Qwen, Ministral, Llama, etc. (OPENROUTER_API_KEY)
  huggingface        Hugging Face Inference Router (HF_TOKEN)
  ollama             Local Ollama server — 100% free/private (OLLAMA_BASE_URL)
  openai_compatible  Any custom OpenAI-compatible server (RAGVUE_BASE_URL, RAGVUE_API_KEY)

Optional model override:
  RAGVUE_JUDGE_MODEL  Overrides the active provider's default model.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import os
import re
from pathlib import Path
from typing import Dict, List


# ── Per-session / per-request runtime config (safe for multi-user cloud apps) ─

_RUNTIME_CONFIG: ContextVar[Dict[str, str] | None] = ContextVar(
    "ragvue_runtime_config", default=None
)


def set_runtime_config(config: Dict[str, str] | None) -> None:
    """Bind provider/key overrides to the current thread/async context only (never mutates os.environ)."""
    _RUNTIME_CONFIG.set(dict(config) if config is not None else None)


@contextmanager
def use_runtime_config(overrides: Dict[str, str]):
    """Temporarily merge key/provider overrides into the current context only."""
    base = dict(_RUNTIME_CONFIG.get() or {})
    base.update({k: v for k, v in overrides.items() if v is not None})
    token = _RUNTIME_CONFIG.set(base)
    try:
        yield
    finally:
        _RUNTIME_CONFIG.reset(token)


def get_config_value(key: str, default: str = "") -> str:
    """Read a config value from the active session ContextVar first, then os.environ."""
    ctx = _RUNTIME_CONFIG.get()
    if ctx is not None and key in ctx:
        return ctx[key]
    return os.getenv(key, default)


# ── Open-weights / OpenAI-compatible provider registry ─────────────────────────

OPEN_WEIGHTS_PROVIDERS: Dict[str, Dict[str, object]] = {
    "mistral": {
        "label": "Mistral API (Ministral)",
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "requires_key": True,
        "default_model": "ministral-8b-latest",
        "models": [
            "ministral-8b-latest",
            "ministral-3b-latest",
            "mistral-small-latest",
        ],
    },
    "openrouter": {
        "label": "OpenRouter (Qwen / Ministral)",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "requires_key": True,
        "default_model": "qwen/qwen3-8b",
        "models": [
            "qwen/qwen3-8b",
            "qwen/qwen-2.5-72b-instruct",
            "mistralai/ministral-8b",
        ],
    },
    "huggingface": {
        "label": "Hugging Face (Qwen / Mistral)",
        "base_url": "https://router.huggingface.co/v1",
        "api_key_env": "HF_TOKEN",
        "requires_key": True,
        "default_model": "Qwen/Qwen2.5-7B-Instruct",
        "models": [
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen3-8B",
            "mistralai/Mistral-Small-24B-Instruct-2501",
        ],
    },
    "ollama": {
        "label": "Ollama (Local — Free)",
        "base_url": "http://localhost:11434/v1",
        "base_url_env": "OLLAMA_BASE_URL",
        "api_key_env": "OLLAMA_API_KEY",
        "requires_key": False,
        "default_model": "qwen3:8b",
        "models": [
            "qwen3:8b",
            "qwen2.5:7b",
            "ministral-3:8b",
        ],
    },
    "openai_compatible": {
        "label": "Custom OpenAI-Compatible",
        "base_url": "",
        "base_url_env": "RAGVUE_BASE_URL",
        "api_key_env": "RAGVUE_API_KEY",
        "requires_key": False,
        "default_model": "qwen3:8b",
        "models": [],
    },
}

_ALL_KEY_ENVS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "MISTRAL_API_KEY",
    "OPENROUTER_API_KEY",
    "HF_TOKEN",
    "RAGVUE_API_KEY",
)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by models like Qwen 3."""
    if not text:
        return ""
    return _THINK_TAG_RE.sub("", text).strip()


# ── Env loading ──────────────────────────────────────────────────────────────

def ensure_env() -> None:
    """Load API keys from .env files for all supported providers."""
    try:
        from dotenv import load_dotenv, find_dotenv
        load_dotenv(find_dotenv(filename=".env", usecwd=True), override=True)
        # parents[3] = project root from ragvue/src/core/llm_judge.py
        load_dotenv(Path(__file__).resolve().parents[3] / ".env", override=True)
        load_dotenv(Path(__file__).resolve().parents[3] / ".env.local", override=True)
    except Exception:
        pass
    # Fallback: raw line parse
    for key_name in _ALL_KEY_ENVS:
        if not os.getenv(key_name):
            for p in [
                Path.cwd() / ".env",
                Path(__file__).resolve().parents[3] / ".env",
                Path.home() / ".env",
            ]:
                if p.exists():
                    for line in p.read_text(encoding="utf-8").splitlines():
                        if line.strip().startswith(f"{key_name}="):
                            os.environ[key_name] = line.split("=", 1)[1].strip().strip("'\"")
                            break
                if os.getenv(key_name):
                    break


# ── Provider helpers ─────────────────────────────────────────────────────────

def get_active_provider() -> str:
    return get_config_value("RAGVUE_JUDGE_PROVIDER", "openai").strip().lower() or "openai"


def has_provider_credentials(provider: str | None = None) -> bool:
    """Return True if the active (or specified) provider has its required key/config."""
    p = (provider or get_active_provider()).lower()
    if p == "anthropic":
        return bool(get_config_value("ANTHROPIC_API_KEY"))
    if p in OPEN_WEIGHTS_PROVIDERS:
        cfg = OPEN_WEIGHTS_PROVIDERS[p]
        if not cfg.get("requires_key", True):
            return True
        return bool(get_config_value(str(cfg["api_key_env"])))
    return bool(get_config_value("OPENAI_API_KEY"))


def default_model() -> str:
    """Return the default model for the active provider (respects RAGVUE_JUDGE_MODEL)."""
    override = get_config_value("RAGVUE_JUDGE_MODEL", "").strip()
    if override:
        return override
    provider = get_active_provider()
    if provider == "anthropic":
        return "claude-haiku-4-5-20251001"
    if provider in OPEN_WEIGHTS_PROVIDERS:
        return str(OPEN_WEIGHTS_PROVIDERS[provider]["default_model"])
    return "gpt-4o-mini"


def _resolve_openai_client_kwargs(provider: str) -> tuple[str, str | None]:
    """Return (api_key, base_url) for OpenAI or any OpenAI-compatible open-weights provider."""
    if provider in OPEN_WEIGHTS_PROVIDERS:
        cfg = OPEN_WEIGHTS_PROVIDERS[provider]
        base_url_env = cfg.get("base_url_env")
        base_url = (
            (get_config_value(str(base_url_env)) if base_url_env else "")
            or get_config_value("OPENAI_BASE_URL")
            or str(cfg.get("base_url", ""))
            or None
        )
        key_env = str(cfg["api_key_env"])
        api_key = get_config_value(key_env) or ("" if cfg.get("requires_key", True) else "ollama")
        return api_key, base_url

    return get_config_value("OPENAI_API_KEY") or "", get_config_value("OPENAI_BASE_URL") or None


def get_openai_compatible_client(provider: str | None = None):
    """Instantiate an OpenAI SDK client configured for the active provider."""
    from openai import OpenAI
    p = (provider or get_active_provider()).lower()
    api_key, base_url = _resolve_openai_client_kwargs(p)
    return OpenAI(api_key=api_key, base_url=base_url)


def call_judge(messages: List[dict], model: str | None = None, temperature: float = 0.0) -> str:
    """Call the LLM judge and return the raw text response (JSON mode).

    Routes to OpenAI, Anthropic, or Open-Weights OpenAI-compatible providers
    based on RAGVUE_JUDGE_PROVIDER.
    """
    provider = get_active_provider()
    m = model or default_model()
    if provider == "anthropic":
        return _call_anthropic(messages, m, temperature)
    return _call_openai(messages, m, temperature, provider=provider)


def call_judge_text(messages: List[dict], model: str | None = None, temperature: float = 0.0) -> str:
    """Call the LLM judge for plain-text output (no JSON response_format).

    Used for non-JSON outputs such as aspect extraction.
    """
    provider = get_active_provider()
    m = model or default_model()
    if provider == "anthropic":
        return _call_anthropic(messages, m, temperature)
    return _call_openai_text(messages, m, temperature, provider=provider)


def call_judge_vision(
    messages: List[dict],
    image_b64: str,
    media_type: str,
    user_text: str,
    model: str | None = None,
    temperature: float = 0.7,
) -> str:
    """Call the LLM judge with an image attachment (vision).

    Injects image + user_text as the final user message.
    Supports OpenAI, Anthropic, and OpenAI-compatible vision APIs.
    """
    provider = get_active_provider()
    m = model or default_model()
    context_msgs = list(messages)

    if provider == "anthropic":
        return _call_anthropic_vision(context_msgs, image_b64, media_type, user_text, m, temperature)
    return _call_openai_vision(context_msgs, image_b64, media_type, user_text, m, temperature, provider=provider)


# ── Provider implementations ─────────────────────────────────────────────────

def _call_openai(
    messages: List[dict],
    model: str,
    temperature: float,
    provider: str = "openai",
) -> str:
    client = get_openai_compatible_client(provider)
    try:
        out = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        # Some open-weights endpoints reject response_format=json_object;
        # retry cleanly without it while keeping OpenAI errors untouched.
        if provider == "openai":
            raise
        err_msg = str(exc).lower()
        if "response_format" in err_msg or "json_object" in err_msg or "400" in err_msg:
            out = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
        else:
            raise
    content = out.choices[0].message.content or ""
    return _strip_think_tags(content) if provider != "openai" else content


def _call_openai_text(
    messages: List[dict],
    model: str,
    temperature: float,
    provider: str = "openai",
) -> str:
    """OpenAI / OpenAI-compatible call without JSON response_format."""
    client = get_openai_compatible_client(provider)
    out = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    content = out.choices[0].message.content or ""
    return _strip_think_tags(content) if provider != "openai" else content


def _call_anthropic(messages: List[dict], model: str, temperature: float) -> str:
    """Anthropic messages.create call. Extracts system message automatically."""
    import anthropic
    system_msg = ""
    user_messages = []
    for m in messages:
        if m["role"] == "system":
            system_msg = m["content"]
        else:
            user_messages.append({"role": m["role"], "content": m["content"]})

    client = anthropic.Anthropic(api_key=get_config_value("ANTHROPIC_API_KEY"))
    kwargs: dict = {
        "model": model,
        "max_tokens": 2048,
        "messages": user_messages,
        "temperature": temperature,
    }
    if system_msg:
        kwargs["system"] = system_msg
    resp = client.messages.create(**kwargs)
    return resp.content[0].text


def _call_openai_vision(
    messages: List[dict],
    image_b64: str,
    media_type: str,
    user_text: str,
    model: str,
    temperature: float,
    provider: str = "openai",
) -> str:
    client = get_openai_compatible_client(provider)
    msgs = [m for m in messages if m["role"] == "system"]
    for m in messages:
        if m["role"] != "system":
            msgs.append(m)
    msgs.append({
        "role": "user",
        "content": [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_b64}"}},
        ],
    })
    out = client.chat.completions.create(model=model, messages=msgs, temperature=temperature)
    content = out.choices[0].message.content or ""
    return _strip_think_tags(content) if provider != "openai" else content


def _call_anthropic_vision(
    messages: List[dict], image_b64: str, media_type: str, user_text: str, model: str, temperature: float
) -> str:
    import anthropic
    system_msg = ""
    user_messages = []
    for m in messages:
        if m["role"] == "system":
            system_msg = m["content"]
        else:
            user_messages.append({"role": m["role"], "content": m["content"]})
    user_messages.append({
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_b64}},
            {"type": "text", "text": user_text},
        ],
    })
    client = anthropic.Anthropic(api_key=get_config_value("ANTHROPIC_API_KEY"))
    kwargs: dict = {
        "model": model,
        "max_tokens": 2048,
        "messages": user_messages,
        "temperature": temperature,
    }
    if system_msg:
        kwargs["system"] = system_msg
    resp = client.messages.create(**kwargs)
    return resp.content[0].text


# ── Streaming variants ────────────────────────────────────────────────────────

def call_judge_text_stream(messages: List[dict], model: str | None = None, temperature: float = 0.7):
    """Streaming version of call_judge_text. Yields text chunks as a generator.

    Routes to OpenAI, Anthropic, or Open-Weights providers based on RAGVUE_JUDGE_PROVIDER.
    """
    provider = get_active_provider()
    m = model or default_model()
    if provider == "anthropic":
        yield from _call_anthropic_stream(messages, m, temperature)
    else:
        yield from _call_openai_text_stream(messages, m, temperature, provider=provider)


def _call_openai_text_stream(
    messages: List[dict],
    model: str,
    temperature: float,
    provider: str = "openai",
):
    """OpenAI / OpenAI-compatible streaming call — yields text delta chunks."""
    client = get_openai_compatible_client(provider)
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def _call_anthropic_stream(messages: List[dict], model: str, temperature: float):
    """Anthropic streaming call — yields text chunks via messages.stream."""
    import anthropic
    system_msg = ""
    user_messages = []
    for m in messages:
        if m["role"] == "system":
            system_msg = m["content"]
        else:
            user_messages.append({"role": m["role"], "content": m["content"]})
    client = anthropic.Anthropic(api_key=get_config_value("ANTHROPIC_API_KEY"))
    kwargs: dict = {
        "model": model,
        "max_tokens": 2048,
        "messages": user_messages,
        "temperature": temperature,
    }
    if system_msg:
        kwargs["system"] = system_msg
    with client.messages.stream(**kwargs) as stream:
        yield from stream.text_stream
