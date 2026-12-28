from functools import lru_cache
from pathlib import Path
import os
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dotenv import load_dotenv
load_dotenv()

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL")
    ollama_chat_model: str = os.getenv("OLLAMA_CHAT_MODEL")
    embeddings_model: str = os.getenv("EMBEDDINGS_MODEL")
    database_url: str = os.getenv("DATABASE_URL")
    documents_dir: Path = Path(os.getenv("DOCUMENTS_DIR"))
    collection_name: str = os.getenv("COLLECTION_NAME")
    reranker_model: str = os.getenv("RERANKER_MODEL")
    weather_mcp_url: str = "http://127.0.0.1:8001/mcp"
    redis_url: str = "redis://127.0.0.1:6379/0"
    chat_rate_limit_per_minute: int = Field(default=0, ge=0)
    llm_cache_enabled: bool = False
    llm_cache_ttl_seconds: int = Field(default=300, gt=0)
    langfuse_enabled: bool = False
    langfuse_base_url: str = "http://127.0.0.1:3000"
    langfuse_public_key: str = "pk-lf-local"
    langfuse_secret_key: str = "sk-lf-local"
    grok_chat_model: str | None = None
    grok_base_url: str | None = None
    grok_chat_api_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings loaded from the environment."""
    return Settings()
