"""Verify Studio routing, request origin and stateless text isolation."""

import json
from http.client import HTTPConnection
from http.server import HTTPServer
from threading import Thread

from nexrag.v1.studio import StudioHandler


def test_studio_only_serves_loopback_and_retains_no_document_state() -> None:
    with HTTPServer(("127.0.0.1", 0), StudioHandler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        port = server.server_port
        origin = f"http://127.0.0.1:{port}"

        def request(method, path, *, host=None, from_origin=None, text=None):
            connection = HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                headers = {"Content-Type": "application/json"}
                if host:
                    headers["Host"] = host
                if from_origin:
                    headers["Origin"] = from_origin
                body = json.dumps({"text": text, "query": "Paris"}) if text else None
                connection.request(method, path, body=body, headers=headers)
                result = connection.getresponse()
                return result.status, result.read(), result.getheader("Content-Security-Policy")
            finally:
                connection.close()

        try:
            status, content, csp = request("GET", "/")
            assert status == 200 and b"NexRAG Studio" in content
            assert csp and "frame-ancestors 'none'" in csp
            assert request("GET", "/studio.js")[0] == 200
            assert request("GET", "/studio.css")[0] == 200
            assert request("GET", "/", host=f"example.test:{port}")[0] == 403
            assert (
                request("POST", "/retrieve", from_origin="https://example.test", text="Paris")[0]
                == 403
            )
            status, first, _ = request("POST", "/retrieve", from_origin=origin, text="Paris trains")
            assert status == 200 and json.loads(first)["evidence"][0]["text"] == "Paris trains"
            status, second, _ = request(
                "POST", "/retrieve", from_origin=origin, text="Berlin trains"
            )
            assert status == 200 and not json.loads(second)["evidence"]
        finally:
            server.shutdown()
            worker.join(4)
