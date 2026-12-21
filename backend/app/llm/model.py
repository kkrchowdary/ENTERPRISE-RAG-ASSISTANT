from functools import lru_cache

from langchain_ollama import ChatOllama

from app.core.config import get_settings


@lru_cache
def get_chat_model() -> ChatOllama:
    """Return the cached Ollama chat model configured for the application."""
    settings = get_settings()
    if getattr(settings, "llm_cache_enabled", False):
        from langchain_redis import RedisCache

        return ChatOllama(
            model=settings.ollama_chat_model,
            base_url=settings.ollama_base_url,
            temperature=0,
            reasoning=False,
            cache=RedisCache(
                redis_url=settings.redis_url,
                ttl=settings.llm_cache_ttl_seconds,
                prefix="rag:llm",
            ),
        )
    return ChatOllama(
        model=settings.ollama_chat_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        reasoning=False,
    )