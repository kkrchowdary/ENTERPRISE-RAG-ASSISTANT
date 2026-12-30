from urllib.parse import urlsplit

from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs

from app.core.config import Settings

# "langfuse" is the Docker Compose service name for the local Langfuse Lite container.
LOCAL_LANGFUSE_HOSTS = {"localhost", "127.0.0.1", "::1", "langfuse"}


def create_tracing_client(settings: Settings) -> Langfuse | None:
    if not settings.langfuse_enabled:
        return None
    url = urlsplit(settings.langfuse_base_url)
    if (
        url.scheme != "http"
        or url.hostname not in LOCAL_LANGFUSE_HOSTS
        or url.username is not None
        or url.password is not None
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
    ):
        raise ValueError("Langfuse Lite must use a local HTTP base URL")
    return Langfuse(
        base_url=settings.langfuse_base_url,
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
    )


def tracing_config(
    config: RunnableConfig | None, public_key: str | None
) -> RunnableConfig | None:
    if public_key is None:
        return config
    return merge_configs(config, {"callbacks": [CallbackHandler(public_key=public_key)]})
