from functools import lru_cache

from langchain_core.caches import BaseCache
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app.core.config import get_settings



@lru_cache
def get_chat_model() -> ChatOpenAI:
    """Return the cached Grok chat model configured for the application."""
    settings = get_settings()
    if not all((settings.grok_chat_model, settings.grok_base_url, settings.grok_chat_api_key)):
        raise ValueError("GROK_CHAT_MODEL, GROK_BASE_URL and GROK_CHAT_API_KEY are required")
    cache: BaseCache | None = None
    if settings.llm_cache_enabled:
        from langchain_redis import RedisCache

        cache = RedisCache(
            redis_url=settings.redis_url,
            ttl=settings.llm_cache_ttl_seconds,
            prefix="rag:llm",
        )
    return ChatOpenAI(
        model=settings.grok_chat_model,
        base_url=settings.grok_base_url,
        api_key=settings.grok_chat_api_key,
        reasoning_effort="low",
        use_responses_api=True,
        cache=cache,
    )



# @lru_cache
# def get_chat_model() -> ChatOllama:
#     """Return the cached Ollama chat model configured for the application."""
#     settings = get_settings()
#     return ChatOllama(
#         model=settings.ollama_chat_model,
#         base_url=settings.ollama_base_url,
#         temperature=0,
#         reasoning=False,
#     )
