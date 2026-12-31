"""Fixed-origin reverse proxy for the dashboard REST, SSE and WebSocket client."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from anyio import CancelScope
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from starlette.responses import StreamingResponse

from .errors import BackendError, BackendUnavailableError

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)
_UPSTREAM_TIMEOUT_SECONDS = 310.0
_STREAM_PATH = "/drowse/v1/sessions/default/stream"

# Never trace the upstream handshake, which includes the bearer token.
_handshake_logger = logging.Logger("drowse.remote", level=logging.CRITICAL)
_handshake_logger.disabled = True

_remote_import_error: ImportError | None = None
try:
    from websockets.asyncio.client import connect
except ImportError as exc:
    _remote_import_error = exc
else:
    class FixedOrigin(connect):
        def process_redirect(self, exc: Exception) -> Exception:
            return exc


class RemoteBody:
    # An async generator's finally block won't run if sending headers fails
    # before the first iteration. Own the response from the start.
    def __init__(self, response: httpx.Response):
        self.response = response

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.response.aiter_bytes()

    async def aclose(self) -> None:
        with CancelScope(shield=True):
            await self.response.aclose()


async def _bridge_socket(ws: WebSocket, upstream: Any) -> None:
    async def outgoing() -> None:
        while True:
            await upstream.send(await ws.receive_text())

    async def incoming() -> None:
        async for msg in upstream:
            await ws.send_text(msg if isinstance(msg, str) else msg.decode())

    tasks = [asyncio.create_task(outgoing()), asyncio.create_task(incoming())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            if not task.cancelled():
                task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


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
        from drowse.server.security import DEFAULT_MAX_REQUEST_BYTES, HttpSecurityMiddleware

        try:
            if _remote_import_error is not None:
                raise _remote_import_error
            import httpx
        except ImportError as exc:
            raise BackendUnavailableError("Install 'drowse.ai[remote]' to use the remote proxy") from exc

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            async with httpx.AsyncClient(
                transport=transport, follow_redirects=False, trust_env=False, timeout=_UPSTREAM_TIMEOUT_SECONDS,
                headers={"authorization": self._authorization},
            ) as client:
                app.state.upstream = client
                yield

        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
        app.state.api_key = api_key
        app.state.ws_origins = set()
        app.add_middleware(HttpSecurityMiddleware, max_request_bytes=DEFAULT_MAX_REQUEST_BYTES)
        app.add_api_route("/drowse/v1/{path:path}", self._proxy_http, methods=["GET", "POST", "PATCH", "PUT", "DELETE"])
        app.add_api_websocket_route(_STREAM_PATH, self._proxy_socket)
        if web:
            from drowse.web import register_web_routes

            register_web_routes(app)
        return app

    async def _proxy_http(self, path: str, request: Request) -> StreamingResponse:
        import httpx
        from drowse.server.runtime import ClosingStreamingResponse

        if any(p in (".", "..") for p in path.split("/")) or "\\" in path:
            raise HTTPException(400, "Invalid API path")
        url = self.origin + "/drowse/v1/" + quote(path, safe="/")
        forward = {
            k: v for k, v in request.headers.items()
            if k in {"accept", "content-type", "x-drowse-request-id", "last-event-id"}
        }
        query = [(k, v) for k, v in request.query_params.multi_items() if k.lower() not in {"token", "api_key"}]
        client: httpx.AsyncClient = request.app.state.upstream
        req = client.build_request(
            request.method, url, params=urlencode(query), headers=forward, content=await request.body(),
        )
        # Pool connections without sharing upstream cookies across local clients.
        req.headers.pop("cookie", None)
        try:
            upstream = await client.send(req, stream=True)
        except httpx.HTTPError:
            raise HTTPException(502, "Remote server unavailable") from None
        body = RemoteBody(upstream)
        async with AsyncExitStack() as resources:
            resources.push_async_callback(body.aclose)
            if upstream.is_redirect:
                raise HTTPException(502, "Remote redirects refused")
            response = ClosingStreamingResponse(
                body, status_code=upstream.status_code,
                headers={k: v for k, v in upstream.headers.items() if k in {"content-type", "content-disposition"}},
            )
            resources.pop_all()
            return response

    async def _proxy_socket(self, ws: WebSocket) -> None:
        from drowse.server.security import ws_auth_ok
        from drowse.server.ws_stream import MAX_WS_MESSAGE_BYTES

        if not ws_auth_ok(ws):
            with suppress(Exception):
                await ws.close(code=1008)
            return
        url = "wss" + self.origin[5:] + _STREAM_PATH
        try:
            async with FixedOrigin(
                url, additional_headers={"authorization": self._authorization},
                logger=_handshake_logger, max_size=MAX_WS_MESSAGE_BYTES,
            ) as upstream:
                await ws.accept(subprotocol="drowse.v1" if "drowse.v1" in ws.scope.get("subprotocols", []) else None)
                await _bridge_socket(ws, upstream)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            # A handshake exception can include sensitive headers.
            logger.error("Remote WebSocket failed (%s)", type(exc).__name__)
            code = 1011
        else:
            code = 1000
        with suppress(Exception):
            await ws.close(code=code)
