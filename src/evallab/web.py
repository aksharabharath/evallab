"""Optional local web UI for EvalLab reports (standard library only)."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .report import render_image_robustness_report, render_report_from_payload


def html_for_report(payload: dict[str, Any]) -> str:
    """Choose the right renderer for a loaded report payload."""
    if "corruptions" in payload and "clean" in payload:
        return render_image_robustness_report(payload)
    if "metrics" in payload:
        return render_report_from_payload(payload)
    pretty = json.dumps(payload, indent=2)
    return f"<!doctype html><html><body><pre>{pretty}</pre></body></html>"


def serve_report(payload: dict[str, Any], host: str = "127.0.0.1", port: int = 8765) -> None:
    """Serve a report locally at / and raw JSON at /report.json."""
    html = html_for_report(payload).encode("utf-8")
    raw = json.dumps(payload, indent=2).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/report.html"):
                body, content_type = html, "text/html; charset=utf-8"
            elif self.path == "/report.json":
                body, content_type = raw, "application/json; charset=utf-8"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving EvalLab report at http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
