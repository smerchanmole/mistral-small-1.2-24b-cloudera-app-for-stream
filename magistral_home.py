"""Serve the project guide at / without changing vLLM's API routes."""

from html import escape
import os
from pathlib import Path


page = Path(__file__).with_name("magistral_home.html").read_text(encoding="utf-8")
for token, variable, default in (
    ("{{PROFILE}}", "MAGISTRAL_ACTIVE_PROFILE", "auto"),
    ("{{CONTEXT}}", "MAGISTRAL_ACTIVE_CONTEXT", "32768"),
    ("{{VLLM_VERSION}}", "MAGISTRAL_ACTIVE_VLLM", "0.34.0"),
    ("{{MODEL}}", "MAGISTRAL_ACTIVE_MODEL", "magistral-small-1.2-24b"),
):
    page = page.replace(token, escape(os.getenv(variable, default)))
PAGE = page.encode("utf-8")
HEADERS = [
    (b"content-type", b"text/html; charset=utf-8"),
    (b"cache-control", b"no-store"),
    (b"content-length", str(len(PAGE)).encode("ascii")),
]


class HomePageMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/":
            await self.app(scope, receive, send)
            return

        method = scope["method"]
        if method not in {"GET", "HEAD"}:
            await self.app(scope, receive, send)
            return

        await send({"type": "http.response.start", "status": 200, "headers": HEADERS})
        await send(
            {
                "type": "http.response.body",
                "body": PAGE if method == "GET" else b"",
            }
        )
