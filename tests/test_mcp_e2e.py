"""Real subprocess end-to-end tests for ``mcp_server.py`` over stdio JSON-RPC 2.0."""

from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MCP_SERVER_SCRIPT = REPO_ROOT / "mcp_server.py"

_NEGATIVE_KEYWORDS = ("화가", "느려", "실망", "최악", "오류", "싫", "불편")


def _classify_stub(text: str) -> dict[str, Any]:
    is_negative = any(keyword in text for keyword in _NEGATIVE_KEYWORDS)
    score = 0.06 if is_negative else 0.94
    is_positive = score >= 0.5
    return {
        "text": text,
        "sentiment": "긍정" if is_positive else "부정",
        "label": "positive" if is_positive else "negative",
        "confidence": round((score if is_positive else 1.0 - score) * 100.0, 2),
        "raw_score": round(score, 4),
    }


class MockSentimentHttpServer:
    """Ephemeral localhost HTTP server mimicking FastAPI ``/health``, ``/predict``, ``/predict/batch``."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                server_ref.requests.append(("GET", self.path, None))
                if self.path == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "model_loaded": True,
                            "backend": "onnx-int8",
                            "max_batch_size": 64,
                            "max_seq_len": 32,
                        },
                    )
                    return
                self._send_json(404, {"detail": "Not Found"})

            def do_POST(self) -> None:  # noqa: N802
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len)
                body = json.loads(raw_body.decode("utf-8"))
                server_ref.requests.append(("POST", self.path, body))

                if self.path == "/predict":
                    text = body["text"]
                    item = _classify_stub(text)
                    item["latency_ms"] = 1.25
                    item["backend"] = "onnx-int8"
                    self._send_json(200, item)
                    return

                if self.path == "/predict/batch":
                    texts = body["texts"]
                    results = [_classify_stub(t) for t in texts]
                    self._send_json(
                        200,
                        {
                            "results": results,
                            "count": len(results),
                            "backend": "onnx-int8",
                            "total_latency_ms": 2.4,
                            "avg_latency_ms": round(2.4 / len(results), 3),
                        },
                    )
                    return

                self._send_json(404, {"detail": "Not Found"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


@pytest.fixture
def mock_api_server() -> Iterator[MockSentimentHttpServer]:
    server = MockSentimentHttpServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


class McpSubprocessClient:
    """Line-oriented JSON-RPC 2.0 driver over real subprocess stdio pipes."""

    def __init__(
        self,
        args: list[str],
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if env_overrides:
            env.update(env_overrides)

        self.proc = subprocess.Popen(
            [sys.executable, str(MCP_SERVER_SCRIPT), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_chunks: list[str] = []
        self.all_stdout_lines: list[str] = []

        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._stdout_queue.put(line)
        self._stdout_queue.put(None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        self._stderr_chunks.append(self.proc.stderr.read())

    def send_raw(self, raw_line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(raw_line + "\n")
        self.proc.stdin.flush()

    def send(self, payload: dict[str, Any]) -> None:
        self.send_raw(json.dumps(payload, ensure_ascii=False))

    def recv_json(self, timeout: float = 5.0) -> tuple[str, dict[str, Any]]:
        try:
            line = self._stdout_queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(
                f"Timed out waiting for MCP stdout response. stderr={''.join(self._stderr_chunks)!r}"
            ) from exc
        if line is None:
            raise EOFError(
                f"MCP subprocess closed stdout unexpectedly. stderr={''.join(self._stderr_chunks)!r}"
            )
        self.all_stdout_lines.append(line)
        return line, json.loads(line)

    def close(self, timeout: float = 5.0) -> tuple[int, list[str], str]:
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            self.proc.stdin.close()
        returncode = self.proc.wait(timeout=timeout)
        self._stdout_thread.join(timeout=timeout)
        self._stderr_thread.join(timeout=timeout)

        leftover: list[str] = []
        while True:
            try:
                item = self._stdout_queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                leftover.append(item)
                self.all_stdout_lines.append(item)

        return returncode, leftover, "".join(self._stderr_chunks)

    def terminate_if_running(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)


@contextmanager
def spawn_mcp_server(
    api_url: str,
    *,
    timeout: float = 5.0,
    env_overrides: dict[str, str] | None = None,
) -> Iterator[McpSubprocessClient]:
    client = McpSubprocessClient(
        ["--api-url", api_url, "--timeout", str(timeout)],
        env_overrides=env_overrides,
    )
    try:
        yield client
    finally:
        client.terminate_if_running()


def _get_unused_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_mcp_full_stdio_lifecycle(mock_api_server: MockSentimentHttpServer) -> None:
    # Enable INFO logging to confirm logs go strictly to stderr and never pollute stdout.
    with spawn_mcp_server(
        mock_api_server.url,
        env_overrides={"KOBERT_MCP_LOG_LEVEL": "INFO"},
    ) as mcp:
        # 1. initialize (2024-11-05)
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-e2e", "version": "1.0.0"},
                },
            }
        )
        _, init_resp = mcp.recv_json()
        assert init_resp["jsonrpc"] == "2.0"
        assert init_resp["id"] == 1
        assert init_resp["result"]["protocolVersion"] == "2024-11-05"
        assert init_resp["result"]["capabilities"] == {"tools": {}}
        assert init_resp["result"]["serverInfo"]["name"] == "kobert-sentiment-mcp"
        assert init_resp["result"]["serverInfo"]["version"] == "3.0.0"

        # 2. notifications/initialized emits NO response -> immediate ping must be the very next line
        mcp.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        mcp.send({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        _, ping_resp = mcp.recv_json()
        assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

        # 3. tools/list
        mcp.send({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        _, tools_resp = mcp.recv_json()
        tools = tools_resp["result"]["tools"]
        tools_by_name = {tool["name"]: tool for tool in tools}
        assert set(tools_by_name.keys()) == {
            "classify_korean_sentiment",
            "classify_korean_sentiment_batch",
            "sentiment_service_health",
        }
        assert tools_by_name["classify_korean_sentiment"]["inputSchema"]["required"] == ["text"]
        assert tools_by_name["classify_korean_sentiment_batch"]["inputSchema"]["required"] == [
            "texts"
        ]
        assert (
            tools_by_name["classify_korean_sentiment_batch"]["inputSchema"]["properties"]["texts"][
                "maxItems"
            ]
            == 64
        )
        assert tools_by_name["sentiment_service_health"]["inputSchema"]["properties"] == {}

        # 4. tools/call: sentiment_service_health
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "sentiment_service_health", "arguments": {}},
            }
        )
        _, health_resp = mcp.recv_json()
        health_result = health_resp["result"]
        assert health_result["isError"] is False
        assert health_result["structuredContent"] == {
            "status": "ok",
            "model_loaded": True,
            "backend": "onnx-int8",
            "max_batch_size": 64,
            "max_seq_len": 32,
        }
        assert json.loads(health_result["content"][0]["text"]) == health_result["structuredContent"]

        # 5. tools/call: classify_korean_sentiment (positive & negative + unescaped UTF-8 check)
        pos_text = "오늘 날씨가 정말 좋아서 기분이 좋습니다"
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "classify_korean_sentiment",
                    "arguments": {"text": pos_text},
                },
            }
        )
        pos_raw_line, pos_resp = mcp.recv_json()
        # Verify ensure_ascii=False preserved raw Korean UTF-8 over stdio
        assert "긍정" in pos_raw_line
        assert pos_text in pos_raw_line
        pos_result = pos_resp["result"]
        assert pos_result["isError"] is False
        assert pos_result["structuredContent"]["sentiment"] == "긍정"
        assert pos_result["structuredContent"]["label"] == "positive"
        assert pos_result["structuredContent"]["text"] == pos_text

        neg_text = "서비스가 너무 느려서 화가 납니다"
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "classify_korean_sentiment",
                    "arguments": {"text": neg_text},
                },
            }
        )
        neg_raw_line, neg_resp = mcp.recv_json()
        assert "부정" in neg_raw_line
        neg_result = neg_resp["result"]
        assert neg_result["isError"] is False
        assert neg_result["structuredContent"]["sentiment"] == "부정"
        assert neg_result["structuredContent"]["label"] == "negative"

        # 6. tools/call: classify_korean_sentiment_batch
        batch_texts = [
            "친절하고 빠른 응대에 정말 만족합니다",
            "배송이 너무 늦어서 실망입니다",
            "이 영화 진짜 재미있다",
        ]
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "classify_korean_sentiment_batch",
                    "arguments": {"texts": batch_texts},
                },
            }
        )
        _, batch_resp = mcp.recv_json()
        batch_result = batch_resp["result"]
        assert batch_result["isError"] is False
        structured = batch_result["structuredContent"]
        assert structured["count"] == 3
        assert [r["label"] for r in structured["results"]] == ["positive", "negative", "positive"]
        assert structured["summary"] == {
            "positive_count": 2,
            "negative_count": 1,
            "positive_ratio": 0.6667,
        }
        assert json.loads(batch_result["content"][0]["text"]) == structured

        # Confirm the mock API actually received the expected HTTP calls
        batch_http_calls = [req for req in mock_api_server.requests if req[1] == "/predict/batch"]
        assert len(batch_http_calls) == 1

        # 7. Clean EOF shutdown with zero non-JSON lines on stdout
        returncode, leftover, stderr_text = mcp.close()
        assert returncode == 0
        assert leftover == []
        assert len(mcp.all_stdout_lines) == 7
        for raw in mcp.all_stdout_lines:
            parsed = json.loads(raw)
            assert parsed["jsonrpc"] == "2.0"
        # INFO logs should have gone to stderr, not stdout
        assert "Starting kobert-sentiment-mcp" in stderr_text


def test_mcp_initialize_protocol_2025_03_26_and_fallback(
    mock_api_server: MockSentimentHttpServer,
) -> None:
    with spawn_mcp_server(mock_api_server.url) as mcp:
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": "init-2025",
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            }
        )
        _, resp_2025 = mcp.recv_json()
        assert resp_2025["id"] == "init-2025"
        assert resp_2025["result"]["protocolVersion"] == "2025-03-26"

        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": "init-fallback",
                "method": "initialize",
                "params": {"protocolVersion": "1999-01-01"},
            }
        )
        _, resp_fallback = mcp.recv_json()
        assert resp_fallback["result"]["protocolVersion"] == "2024-11-05"

        returncode, leftover, _ = mcp.close()
        assert returncode == 0
        assert leftover == []


def test_mcp_error_paths_over_stdio(mock_api_server: MockSentimentHttpServer) -> None:
    with spawn_mcp_server(mock_api_server.url) as mcp:
        # Malformed JSON -> -32700
        mcp.send_raw("{not valid json")
        _, parse_err = mcp.recv_json()
        assert parse_err["id"] is None
        assert parse_err["error"]["code"] == -32700

        # Unknown method -> -32601
        mcp.send({"jsonrpc": "2.0", "id": 10, "method": "resources/list"})
        _, method_err = mcp.recv_json()
        assert method_err["id"] == 10
        assert method_err["error"]["code"] == -32601

        # Unknown tool -> -32602
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "unknown_tool_name", "arguments": {}},
            }
        )
        _, tool_err = mcp.recv_json()
        assert tool_err["id"] == 11
        assert tool_err["error"]["code"] == -32602

        # Empty / whitespace text -> tool-level isError=True
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "classify_korean_sentiment",
                    "arguments": {"text": "   "},
                },
            }
        )
        _, empty_text_resp = mcp.recv_json()
        assert empty_text_resp["id"] == 12
        assert empty_text_resp["result"]["isError"] is True
        assert "non-empty" in empty_text_resp["result"]["content"][0]["text"]

        # Empty batch -> tool-level isError=True
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "classify_korean_sentiment_batch",
                    "arguments": {"texts": []},
                },
            }
        )
        _, empty_batch_resp = mcp.recv_json()
        assert empty_batch_resp["result"]["isError"] is True

        # Server remains healthy after errors
        mcp.send({"jsonrpc": "2.0", "id": 14, "method": "ping"})
        _, ping_resp = mcp.recv_json()
        assert ping_resp == {"jsonrpc": "2.0", "id": 14, "result": {}}

        returncode, leftover, _ = mcp.close()
        assert returncode == 0
        assert leftover == []
        # Validation errors should not have hit the HTTP server
        assert mock_api_server.requests == []


def test_mcp_unreachable_api_returns_actionable_tool_error() -> None:
    closed_port = _get_unused_localhost_port()
    unreachable_url = f"http://127.0.0.1:{closed_port}"

    with spawn_mcp_server(unreachable_url, timeout=1.5) as mcp:
        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "sentiment_service_health", "arguments": {}},
            }
        )
        _, health_err = mcp.recv_json()
        assert health_err["id"] == 1
        assert health_err["result"]["isError"] is True
        msg = health_err["result"]["content"][0]["text"]
        assert unreachable_url in msg
        assert "docker compose up" in msg or "--direct" in msg

        mcp.send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "classify_korean_sentiment",
                    "arguments": {"text": "오늘 기분이 좋다"},
                },
            }
        )
        _, predict_err = mcp.recv_json()
        assert predict_err["result"]["isError"] is True
        assert unreachable_url in predict_err["result"]["content"][0]["text"]

        returncode, leftover, _ = mcp.close()
        assert returncode == 0
        assert leftover == []
