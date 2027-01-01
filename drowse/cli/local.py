"""Local CLI requests to the resident drowse server."""

import json
import os
from http.client import HTTPConnection, HTTPException
from typing import Any

from drowse.cli.context import CliError, exit_code_for
from drowse.cli.spec import JSON, arg, bounded_int


def local_request(port: int, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("DROWSE_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    conn = HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request(method, path, json.dumps(body) if body else None, headers)
        response = conn.getresponse()
        raw = response.read()
    except (OSError, HTTPException, ValueError) as exc:
        raise CliError(f"Cannot contact drowse serve on port {port}", exit_code=1) from exc
    finally:
        conn.close()

    try:
        result = json.loads(raw)
    except ValueError as exc:
        if response.status < 400:
            raise CliError("Invalid JSON response from drowse serve", exit_code=1) from exc
        result = {}
    if response.status >= 400:
        detail = result["detail"] if isinstance(result, dict) and "detail" in result else response.reason
        raise CliError(detail, exit_code=exit_code_for(response.status))
    return result


LIVE = (arg("-P", "--port", type=bounded_int(1, 65535), default=8000, help="Local drowse serve port"), JSON)
