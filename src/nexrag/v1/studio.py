"""Local-only Studio for a small text and query."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from typing import Any

from nexrag.exceptions import NexRAGError

from ._clients import NexRAG

_MAX_BODY = 1_048_576
_TIMEOUT = 3


class StudioHandler(BaseHTTPRequestHandler):
    """Handle only exact Studio routes on the bound loopback authority."""

    def setup(self) -> None:
        self.request.settimeout(_TIMEOUT)
        super().setup()

    @property
    def authority(self) -> str:
        assert isinstance(self.server, HTTPServer)
        return f"127.0.0.1:{self.server.server_port}"

    def _respond(self, status: HTTPStatus, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        )
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: HTTPStatus, value: dict[str, Any]) -> None:
        self._respond(status, json.dumps(value).encode(), "application/json")

    def _trusted_host(self) -> bool:
        return self.headers.get_all("Host") == [self.authority]

    def do_GET(self) -> None:
        if not self._trusted_host():
            self._json(HTTPStatus.FORBIDDEN, {"error": "Open the Studio loopback URL."})
            return
        asset = {
            "/": ("studio.html", "text/html; charset=utf-8"),
            "/studio.js": ("studio.js", "text/javascript; charset=utf-8"),
            "/studio.css": ("studio.css", "text/css; charset=utf-8"),
        }.get(self.path)
        if asset is None:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Unknown route."})
            return
        filename, mime = asset
        body = files("nexrag.v1").joinpath("_studio", filename).read_bytes()
        self._respond(HTTPStatus.OK, body, mime)

    def do_POST(self) -> None:
        if not self._trusted_host() or self.headers.get_all("Origin") != [
            f"http://{self.authority}"
        ]:
            self._json(HTTPStatus.FORBIDDEN, {"error": "Use the local Studio page."})
            return
        if self.path != "/retrieve":
            self._json(HTTPStatus.NOT_FOUND, {"error": "Unknown route."})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get_content_type() != "application/json"
            or self.headers.get("Transfer-Encoding") is not None
            or len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdecimal()
            or len(lengths[0]) > 7
        ):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Send a sized JSON request."})
            return
        length = int(lengths[0])
        if not 1 <= length <= _MAX_BODY:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Check the input size."})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if type(payload) is not dict or set(payload) != {"text", "query"}:
                raise ValueError
            with NexRAG() as engine:
                engine.ingest(payload["text"], source="local input")
                result = engine.retrieve(payload["query"])
        except (ValueError, NexRAGError, TimeoutError):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Enter valid text and a search query."})
        else:
            self._json(
                HTTPStatus.OK,
                {
                    "status": result.status,
                    "trace_id": result.trace_id,
                    "evidence": [
                        {"text": item.text, "score": item.score, "position": item.position}
                        for item in result.evidence
                    ],
                },
            )

    def log_message(self, format: str, *args: object) -> None:
        """Studio does not record request data."""


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NexRAG Studio on loopback.")
    parser.add_argument(
        "--port", type=int, default=0, help="Choose a port or let the OS assign one."
    )
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Use a port between 0 and 65535.")
    with HTTPServer(("127.0.0.1", args.port), StudioHandler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
