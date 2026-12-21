import logging
import math

from redis.exceptions import RedisError
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

_INCREMENT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 or redis.call('TTL', KEYS[1]) < 0 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return {count, redis.call('TTL', KEYS[1])}
"""


class ChatRateLimitMiddleware:
    """Optionally limit chat requests per peer using a Redis fixed window."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in {"/chat", "/chat/stream"}
        ):
            await self.app(scope, receive, send)
            return

        state = scope["app"].state
        limit = state.chat_rate_limit_per_minute
        if not limit:
            await self.app(scope, receive, send)
            return

        peer = scope.get("client")
        key = f"rag:chat-rate:{peer[0] if peer else 'unknown'}"
        try:
            count, ttl = await state.rate_limit_redis.eval(_INCREMENT, 1, key, 60)
        except (RedisError, TimeoutError) as exc:
            logger.error("chat.rate_limit_unavailable", extra={"error_type": type(exc).__name__})
            response = JSONResponse({"detail": "Rate limiter unavailable"}, status_code=503)
            await response(scope, receive, send)
            return
        if count > limit:
            response = JSONResponse(
                {"detail": "Chat rate limit exceeded"},
                status_code=429,
                headers={"Retry-After": str(max(1, math.ceil(ttl)))},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
