from functools import lru_cache

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app.core.config import get_settings



@lru_cache
def get_chat_model() -> ChatOpenAI:
    """Return the cached Grok chat model configured for the application."""
    settings = get_settings()
    return ChatOpenAI(
        model=settings.grok_chat_model,
        base_url=settings.grok_chat_base_url,
        api_key=settings.grok_chat_api_key,
        reasoning_effort="low",
        use_responses_api=True,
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