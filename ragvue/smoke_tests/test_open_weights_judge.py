"""Unit tests for open-weights judge providers (Ministral, Qwen via Mistral/OpenRouter/HF/Ollama)."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ragvue.src.core import llm_judge
from ragvue.src.core.utils import safe_json_obj


def test_default_models_for_all_providers(monkeypatch):
    monkeypatch.delenv("RAGVUE_JUDGE_MODEL", raising=False)

    monkeypatch.setenv("RAGVUE_JUDGE_PROVIDER", "openai")
    assert llm_judge.default_model() == "gpt-4o-mini"

    monkeypatch.setenv("RAGVUE_JUDGE_PROVIDER", "anthropic")
    assert llm_judge.default_model() == "claude-haiku-4-5-20251001"

    monkeypatch.setenv("RAGVUE_JUDGE_PROVIDER", "mistral")
    assert llm_judge.default_model() == "ministral-8b-latest"

    monkeypatch.setenv("RAGVUE_JUDGE_PROVIDER", "openrouter")
    assert llm_judge.default_model() == "qwen/qwen3-8b"

    monkeypatch.setenv("RAGVUE_JUDGE_PROVIDER", "huggingface")
    assert llm_judge.default_model() == "Qwen/Qwen2.5-7B-Instruct"

    monkeypatch.setenv("RAGVUE_JUDGE_PROVIDER", "ollama")
    assert llm_judge.default_model() == "qwen3:8b"

    # Explicit RAGVUE_JUDGE_MODEL always takes precedence
    monkeypatch.setenv("RAGVUE_JUDGE_MODEL", "ministral-3:8b")
    assert llm_judge.default_model() == "ministral-3:8b"


def test_strip_think_tags_for_qwen3():
    raw = '<think>Let me analyze the claim carefully.</think>\n{"score": 0.85, "reason": "grounded"}'
    cleaned = llm_judge._strip_think_tags(raw)
    assert cleaned == '{"score": 0.85, "reason": "grounded"}'
    assert safe_json_obj(raw) == {"score": 0.85, "reason": "grounded"}


def test_has_provider_credentials(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    assert llm_judge.has_provider_credentials("ollama") is True
    assert llm_judge.has_provider_credentials("mistral") is False

    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    assert llm_judge.has_provider_credentials("mistral") is True


def test_open_weights_fallback_when_json_object_rejected(monkeypatch):
    monkeypatch.setenv("RAGVUE_JUDGE_PROVIDER", "ollama")
    monkeypatch.delenv("RAGVUE_JUDGE_MODEL", raising=False)

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='<think>ok</think>{"score": 1.0}'))]
    )
    fake_client = MagicMock()
    # First call (with response_format) raises 400; fallback call succeeds
    fake_client.chat.completions.create.side_effect = [
        Exception("400 response_format json_object not supported"),
        fake_resp,
    ]

    with patch.object(llm_judge, "get_openai_compatible_client", return_value=fake_client):
        result = llm_judge.call_judge([{"role": "user", "content": "Evaluate"}])

    assert result == '{"score": 1.0}'
    assert fake_client.chat.completions.create.call_count == 2


def test_runtime_config_isolates_concurrent_users(monkeypatch):
    """Per-session ContextVar config must never leak into os.environ or other threads."""
    import threading

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    results = {}

    def user_thread(name: str, cfg: dict[str, str]):
        llm_judge.set_runtime_config(cfg)
        results[name] = (
            llm_judge.get_active_provider(),
            llm_judge.get_config_value("OPENAI_API_KEY"),
            llm_judge.get_config_value("MISTRAL_API_KEY"),
        )

    t1 = threading.Thread(
        target=user_thread,
        args=("alice", {"RAGVUE_JUDGE_PROVIDER": "openai", "OPENAI_API_KEY": "sk-alice"}),
    )
    t2 = threading.Thread(
        target=user_thread,
        args=("bob", {"RAGVUE_JUDGE_PROVIDER": "mistral", "MISTRAL_API_KEY": "ms-bob"}),
    )
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert results["alice"] == ("openai", "sk-alice", "")
    assert results["bob"] == ("mistral", "", "ms-bob")
    assert os.getenv("OPENAI_API_KEY") is None
    assert os.getenv("MISTRAL_API_KEY") is None


def test_streamlit_app_never_writes_user_keys_to_os_environ():
    """Guardrail: streamlit_app.py must never mutate process-global os.environ."""
    import re
    from pathlib import Path

    app_src = Path(__file__).resolve().parents[2] / "streamlit_app.py"
    text = app_src.read_text(encoding="utf-8")
    assert re.search(r"os\.environ\[", text) is None, "Found unsafe os.environ[...] write in streamlit_app.py!"
    assert "def _get_storage_dir()" in text
    assert "ragvue_sessions" in text
