"""Shared access-key protection for demo API endpoints."""

import hmac
import os
from urllib.parse import parse_qs

from starlette.responses import JSONResponse


class AccessKeyMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        path = scope.get("path", "")

        protected = (
            path == "/ws/frames"
            or path == "/sessions"
            or path.startswith("/sessions/")
            or path.startswith("/register")
        )

        if kind not in ("http", "websocket") or not protected:
            await self.app(scope, receive, send)
            return

        expected = os.environ.get("ASSEMBLEGUIDE_ACCESS_KEY", "")
        railway = bool(os.environ.get("RAILWAY_ENVIRONMENT_ID"))

        if not expected and not railway:
            await self.app(scope, receive, send)
            return

        query = parse_qs(
            scope.get("query_string", b"").decode(
                "utf-8", errors="replace"
            )
        )
        keys = query.get("key", [])

        allowed = (
            bool(expected)
            and len(keys) == 1
            and hmac.compare_digest(
                keys[0].encode("utf-8"),
                expected.encode("utf-8"),
            )
        )

        if not allowed:
            if kind == "websocket":
                await send({
                    "type": "websocket.close",
                    "code": 1008,
                })
            else:
                response = JSONResponse(
                    {"detail": "Access denied"},
                    status_code=403,
                )
                await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
