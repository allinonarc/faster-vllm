#!/usr/bin/env python3
"""Tiny stdlib-only web UI + streaming proxy for the vLLM server.

- GET  /            -> serves index.html (the chat UI)
- POST /api/chat    -> proxies to vLLM /v1/chat/completions with stream=true and
                       relays the SSE bytes straight back to the browser.
No third-party deps, so it runs on python:3.12-slim with nothing to install.
"""
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VLLM_URL = os.environ.get("VLLM_URL", "http://vllm:8100").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen3.6-35b-a3b")
PORT = int(os.environ.get("WEBUI_PORT", "8080"))
HERE = os.path.dirname(os.path.abspath(__file__))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quieter logs
        pass

    def _send(self, code, body: bytes, ctype="text/html; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read())
        elif self.path == "/config":
            self._send(200, json.dumps({"model": MODEL}).encode(), "application/json")
        elif self.path == "/health":
            self._send(200, b'{"ok":true}', "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/chat":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self._send(400, b"bad json", "text/plain")
            return

        req_body = {
            "model": MODEL,
            "messages": payload.get("messages", []),
            "max_tokens": int(payload.get("max_tokens", 1024)),
            "temperature": payload.get("temperature", 0.7),
            "stream": True,
            "stream_options": {"include_usage": True},  # final chunk carries token counts
        }
        # Thinking on/off: client sends "thinking": true/false -> Qwen3 template kwarg.
        if "thinking" in payload:
            req_body["chat_template_kwargs"] = {"enable_thinking": bool(payload["thinking"])}
        body = json.dumps(req_body).encode()

        req = urllib.request.Request(
            f"{VLLM_URL}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            upstream = urllib.request.urlopen(req, timeout=600)
        except Exception as e:
            msg = f"data: {json.dumps({'error': str(e)})}\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg.encode())
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                chunk = upstream.read(256)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    print(f"webui on :{PORT} -> {VLLM_URL} (model {MODEL})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
