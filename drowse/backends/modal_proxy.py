"""Fixed-origin reverse proxy for the dashboard REST, SSE and WebSocket client."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, suppress
from typing import Any
from urllib.parse import quote, urlencode

from anyio import CancelScope
from fastapi import FastAPI, HTTPException, Request, WebSocket
from starlette.responses import StreamingResponse

from .errors import BackendError, BackendUnavailableError


class ModalProxy:
    backend_name = "remote-http"

    def __init__(self, origin: str, bearer: str):
        from drowse.server.security import parse_origin

        target = parse_origin(origin)
        if (
            not target
            or target[0] != "https"
            or not target[2]
            or not re.fullmatch(r"https://[A-Za-z0-9.-]+(?::[0-9]+)?", origin)
        ):
            raise BackendError("Expected a bare HTTPS server origin without credentials or path")
        if not bearer or not bearer.isascii() or not bearer.isprintable() or " " in bearer:
            raise BackendError("Set DROWSE_REMOTE_API_KEY to a valid bearer key")
        self.origin = origin
        self._authorization = "Bearer " + bearer

    def create_app(self, *, api_key: str | None = None, web: bool = True, transport: Any = None) -> FastAPI:
        from drowse.server.runtime import ClosingStreamingResponse
        from drowse.server.security import DEFAULT_MAX_REQUEST_BYTES, HttpSecurityMiddleware, ws_auth_ok
        from drowse.server.ws_stream import MAX_WS_MESSAGE_BYTES

        try:
            import httpx
            from websockets.asyncio.client import connect
        except ImportError as exc:
            raise BackendUnavailableError("Install pip install 'drowse.ai[remote]'") from exc

        class FixedOrigin(connect):
            def process_redirect(self, exc: Exception) -> Exception:
                return exc

        class RemoteBody:
            # A generator's finally block won't run if sending the headers fails
            # before the first iteration. Own the open resources from the start.
            def __init__(self, response: httpx.Response, resources: AsyncExitStack):
                self.response = response
                self.resources = resources

            def __aiter__(self) -> AsyncIterator[bytes]:
                return self.response.aiter_bytes()

            async def aclose(self) -> None:
                with CancelScope(shield=True):
                    await self.resources.aclose()

        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        app.state.api_key = api_key
        app.state.ws_origins = set()
        app.add_middleware(HttpSecurityMiddleware, max_request_bytes=DEFAULT_MAX_REQUEST_BYTES)
        headers = {"authorization": self._authorization}

        @app.api_route("/drowse/v1/{path:path}", methods=["GET", "POST", "PATCH", "PUT", "DELETE"])
        async def proxy(path: str, request: Request) -> StreamingResponse:
            if any(p in (".", "..") for p in path.split("/")) or "\\" in path:
                raise HTTPException(400, "Invalid API path")
            url = self.origin + "/drowse/v1/" + quote(path, safe="/")
            forward = {
                k: v
                for k, v in request.headers.items()
                if k in {"accept", "content-type", "x-drowse-request-id", "last-event-id"}
            }
            query = [(k, v) for k, v in request.query_params.multi_items() if k.lower() not in {"token", "api_key"}]
            body = await request.body()
            async with AsyncExitStack() as resources:
                client = httpx.AsyncClient(transport=transport, follow_redirects=False, trust_env=False, timeout=310.0)
                resources.push_async_callback(client.aclose)
                req = client.build_request(
                    request.method, url, params=urlencode(query), headers={**forward, **headers}, content=body
                )
                try:
                    upstream = await client.send(req, stream=True)
                except httpx.HTTPError:
                    raise HTTPException(502, "Remote server unavailable") from None
                resources.push_async_callback(upstream.aclose)
                if upstream.is_redirect:
                    raise HTTPException(502, "Remote redirects refused")
                return ClosingStreamingResponse(
                    RemoteBody(upstream, resources.pop_all()),
                    status_code=upstream.status_code,
                    headers={k: v for k, v in upstream.headers.items() if k in {"content-type", "content-disposition"}},
                )

        @app.websocket("/drowse/v1/sessions/default/stream")
        async def socket(ws: WebSocket) -> None:
            if not ws_auth_ok(ws):
                with suppress(Exception):
                    await ws.close(code=1008)
                return
            url = "wss" + self.origin[5:] + "/drowse/v1/sessions/default/stream"
            # Suppress handshake trace logging (it includes Authorization).
            logger = logging.Logger("drowse.remote", level=logging.CRITICAL)
            logger.disabled = True
            try:
                async with FixedOrigin(
                    url, additional_headers=headers, logger=logger, max_size=MAX_WS_MESSAGE_BYTES
                ) as upstream:
                    await ws.accept(
                        subprotocol="drowse.v1" if "drowse.v1" in ws.scope.get("subprotocols", []) else None
                    )

                    async def outgoing() -> None:
                        while True:
                            await upstream.send(await ws.receive_text())

                    async def incoming() -> None:
                        async for msg in upstream:
                            await ws.send_text(msg if isinstance(msg, str) else msg.decode())

                    tasks = [asyncio.create_task(outgoing()), asyncio.create_task(incoming())]
                    try:
                        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
            except Exception:
                code = 1011
            else:
                code = 1000
            with suppress(Exception):
                await ws.close(code=code)

        if web:
            from drowse.web import register_web_routes

            register_web_routes(app)
        return app
