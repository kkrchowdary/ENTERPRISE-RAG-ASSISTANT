from types import SimpleNamespace

import pytest

from app.llm import model


@pytest.mark.parametrize("enabled", [False, True])
def test_grok_model_preserves_optional_redis_cache(monkeypatch, enabled):
    settings = SimpleNamespace(
        grok_chat_model="test-model",
        grok_base_url="https://example.test/v1",
        grok_chat_api_key="test-key",
        llm_cache_enabled=enabled,
        redis_url="redis://localhost:6379/0",
        llm_cache_ttl_seconds=300,
    )
    monkeypatch.setattr(model, "get_settings", lambda: settings)
    monkeypatch.setattr(model, "ChatOpenAI", lambda **kwargs: kwargs)
    monkeypatch.setattr("langchain_redis.RedisCache", lambda **kwargs: kwargs)
    model.get_chat_model.cache_clear()
    try:
        result = model.get_chat_model()
        assert result["model"] == settings.grok_chat_model
        assert result["base_url"] == settings.grok_base_url
        assert result["api_key"] == settings.grok_chat_api_key
        assert result["cache"] == ({
            "redis_url": settings.redis_url,
            "ttl": 300,
            "prefix": "rag:llm",
        } if enabled else None)
    finally:
        model.get_chat_model.cache_clear()


def test_grok_model_requires_configuration(monkeypatch):
    monkeypatch.setattr(model, "get_settings", lambda: SimpleNamespace(
        grok_chat_model=None, grok_base_url=None, grok_chat_api_key=None,
    ))
    model.get_chat_model.cache_clear()
    with pytest.raises(ValueError, match="GROK_CHAT_MODEL"):
        model.get_chat_model()
