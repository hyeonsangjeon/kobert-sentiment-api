"""Stdio Model Context Protocol (MCP) server for local KoBERT Korean sentiment classification.

Implements newline-delimited JSON-RPC 2.0 over stdin/stdout (MCP 2024-11-05 & 2025-03-26)
using only the Python standard library in the default HTTP mode.

Modes:
  - HTTP mode (default): proxies tool calls to a running KoBERT FastAPI server
    (configure via ``--api-url`` or ``KOBERT_API_URL``, default ``http://127.0.0.1:5000``).
  - Direct mode (``--direct`` or ``KOBERT_MCP_MODE=direct``): lazily imports
    ``SentimentPredictor`` from ``model.py`` on the first tool call for in-process inference.

All logs go strictly to ``sys.stderr``; ``sys.stdout`` carries only JSON-RPC messages.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Protocol, TextIO

SERVER_NAME = "kobert-sentiment-mcp"
SERVER_VERSION = "3.0.0"

DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = frozenset({"2024-11-05", "2025-03-26"})

DEFAULT_API_URL = "http://127.0.0.1:5000"
DEFAULT_API_TIMEOUT = 10.0

MAX_TEXT_LENGTH = 1000
MAX_BATCH_SIZE = 64
DEFAULT_MAX_SEQ_LEN = 32

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602

TOOL_CLASSIFY_SINGLE = "classify_korean_sentiment"
TOOL_CLASSIFY_BATCH = "classify_korean_sentiment_batch"
TOOL_HEALTH = "sentiment_service_health"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": TOOL_CLASSIFY_SINGLE,
        "description": (
            "Classify sentiment/tone (positive/negative, 긍정/부정) of a single Korean text "
            "locally using KoBERT ONNX INT8 with zero LLM API token cost."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_TEXT_LENGTH,
                    "description": "Korean sentence or comment to classify",
                }
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": TOOL_CLASSIFY_BATCH,
        "description": (
            "Classify sentiment/tone of multiple Korean texts (1 to 64) in a single batched "
            "local inference call with aggregate positive/negative summary statistics."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "texts": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_TEXT_LENGTH,
                    },
                    "minItems": 1,
                    "maxItems": MAX_BATCH_SIZE,
                    "description": "List of Korean texts to classify in one batch",
                }
            },
            "required": ["texts"],
            "additionalProperties": False,
        },
    },
    {
        "name": TOOL_HEALTH,
        "description": (
            "Check local KoBERT sentiment service readiness, active inference backend "
            "(onnx-int8, onnx-fp32, pytorch-fp32), and batch/sequence limits."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]

KNOWN_TOOLS = frozenset(tool["name"] for tool in TOOL_DEFINITIONS)

logger = logging.getLogger(SERVER_NAME)


class SentimentClientError(RuntimeError):
    """Raised when the underlying HTTP API or direct predictor fails."""


class SentimentClient(Protocol):
    """Protocol shared by HTTP and direct-mode inference clients."""

    def health(self) -> dict[str, Any]: ...

    def predict(self, text: str) -> dict[str, Any]: ...

    def predict_batch(self, texts: list[str]) -> dict[str, Any]: ...


def _is_positive_result(item: dict[str, Any]) -> bool:
    label = item.get("label")
    if isinstance(label, str):
        lowered = label.lower()
        if lowered == "positive":
            return True
        if lowered == "negative":
            return False

    sentiment = item.get("sentiment")
    if sentiment == "긍정":
        return True
    if sentiment == "부정":
        return False

    raw_score = item.get("raw_score")
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        return float(raw_score) >= 0.5
    return False


def _enrich_batch_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure batch payload contains aggregate positive/negative summary statistics."""
    results = payload.get("results")
    if not isinstance(results, list):
        raise SentimentClientError(
            "Invalid batch response from sentiment service: missing 'results' list."
        )

    total = len(results)
    positive_count = sum(
        1 for item in results if isinstance(item, dict) and _is_positive_result(item)
    )
    negative_count = total - positive_count
    positive_ratio = round(positive_count / total, 4) if total else 0.0

    enriched = dict(payload)
    enriched.setdefault("count", total)
    enriched["summary"] = {
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_ratio": positive_ratio,
    }
    return enriched


def _extract_error_detail(body: str) -> str:
    """Extract a readable detail string from a FastAPI/JSON HTTP error body."""
    stripped = body.strip()
    if not stripped:
        return ""
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped[:300]

    if isinstance(parsed, dict):
        detail = parsed.get("detail") or parsed.get("error") or parsed.get("message")
        if isinstance(detail, str):
            return detail
        if detail is not None:
            return json.dumps(detail, ensure_ascii=False)[:300]
    return stripped[:300]


class SentimentApiClient:
    """Stdlib HTTP client targeting a running KoBERT FastAPI service."""

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        timeout: float = DEFAULT_API_TIMEOUT,
    ) -> None:
        normalized = api_url.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError(f"api_url must start with http:// or https://, got {api_url!r}")
        if timeout <= 0:
            raise ValueError(f"timeout must be positive, got {timeout!r}")
        self.api_url = normalized
        self.timeout = float(timeout)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.api_url}{path}"
        headers = {"Accept": "application/json"}
        data: bytes | None = None

        if payload is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(url, data=data, headers=headers, method=method)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except OSError:
                err_body = ""
            detail = _extract_error_detail(err_body)
            suffix = f": {detail}" if detail else ""
            raise SentimentClientError(
                f"KoBERT API returned HTTP {exc.code} for {method} {path}{suffix}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise SentimentClientError(
                f"Unable to reach KoBERT sentiment API at {self.api_url} ({reason}). "
                "Start the local server with 'docker compose up' or "
                "'uv run uvicorn app:app --port 5000', or start this MCP server "
                "with '--direct' for in-process inference."
            ) from exc

        try:
            parsed = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise SentimentClientError(
                f"KoBERT API returned invalid JSON for {method} {path}: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise SentimentClientError(
                f"KoBERT API returned unexpected payload type for {method} {path}: "
                f"expected JSON object."
            )
        return parsed

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def predict(self, text: str) -> dict[str, Any]:
        return self._request("POST", "/predict", {"text": text})

    def predict_batch(self, texts: list[str]) -> dict[str, Any]:
        return self._request("POST", "/predict/batch", {"texts": texts})


def _resolve_backend_name(predictor: Any, fallback: str | None) -> str:
    backend_name = getattr(predictor, "backend_name", None)
    if isinstance(backend_name, str) and backend_name:
        return backend_name

    backend_obj = getattr(predictor, "backend", None)
    if isinstance(backend_obj, str) and backend_obj:
        return backend_obj
    if backend_obj is not None:
        for attr in ("name", "backend_name"):
            value = getattr(backend_obj, attr, None)
            if isinstance(value, str) and value:
                return value

    return fallback or "auto"


class DirectSentimentClient:
    """In-process sentiment client that lazily loads ``SentimentPredictor`` from ``model.py``."""

    def __init__(
        self,
        model_dir: str | None = None,
        backend: str | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.backend = backend
        self._predictor: Any | None = None

    def _ensure_predictor(self) -> Any:
        if self._predictor is not None:
            return self._predictor

        logger.info("Lazily initializing SentimentPredictor in direct mode...")
        try:
            with contextlib.redirect_stdout(sys.stderr):
                from model import SentimentPredictor  # noqa: PLC0415

                sig = inspect.signature(SentimentPredictor.__init__)
                params = sig.parameters
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
                kwargs: dict[str, Any] = {}
                if self.model_dir is not None and (accepts_var_kw or "model_dir" in params):
                    kwargs["model_dir"] = self.model_dir
                if self.backend is not None and (accepts_var_kw or "backend" in params):
                    kwargs["backend"] = self.backend

                self._predictor = SentimentPredictor(**kwargs)
        except ModuleNotFoundError as exc:
            raise SentimentClientError(
                f"Direct mode dependency missing ({exc}). "
                "Run with 'uv run python mcp_server.py --direct' so project runtime "
                "dependencies are available, or use default HTTP mode against 'docker compose up'."
            ) from exc
        except Exception as exc:
            raise SentimentClientError(
                f"Failed to initialize local SentimentPredictor in direct mode: {exc}"
            ) from exc

        logger.info(
            "Direct SentimentPredictor ready (backend=%s).",
            _resolve_backend_name(self._predictor, self.backend),
        )
        return self._predictor

    def health(self) -> dict[str, Any]:
        predictor = self._ensure_predictor()
        if hasattr(predictor, "health") and callable(predictor.health):
            with contextlib.redirect_stdout(sys.stderr):
                result = predictor.health()
            if isinstance(result, dict):
                return result

        max_seq_len = getattr(
            predictor,
            "max_seq_len",
            getattr(predictor, "seq_len", DEFAULT_MAX_SEQ_LEN),
        )
        max_batch_size = getattr(predictor, "max_batch_size", MAX_BATCH_SIZE)
        return {
            "status": "ok",
            "model_loaded": True,
            "backend": _resolve_backend_name(predictor, self.backend),
            "max_batch_size": int(max_batch_size),
            "max_seq_len": int(max_seq_len),
            "mode": "direct",
        }

    def predict(self, text: str) -> dict[str, Any]:
        predictor = self._ensure_predictor()
        start = time.perf_counter()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = predictor.predict(text)
        except Exception as exc:
            raise SentimentClientError(f"Direct inference failed: {exc}") from exc
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if not isinstance(result, dict):
            raise SentimentClientError("Direct predictor.predict() returned non-dict result.")

        enriched = dict(result)
        enriched.setdefault("label", "positive" if _is_positive_result(enriched) else "negative")
        enriched.setdefault("latency_ms", elapsed_ms)
        enriched.setdefault("backend", _resolve_backend_name(predictor, self.backend))
        return enriched

    def predict_batch(self, texts: list[str]) -> dict[str, Any]:
        predictor = self._ensure_predictor()
        start = time.perf_counter()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if hasattr(predictor, "predict_batch") and callable(predictor.predict_batch):
                    raw = predictor.predict_batch(texts)
                else:
                    raw = [predictor.predict(t) for t in texts]
        except Exception as exc:
            raise SentimentClientError(f"Direct batch inference failed: {exc}") from exc
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        backend_name = _resolve_backend_name(predictor, self.backend)

        if isinstance(raw, dict):
            payload = dict(raw)
            items = payload.get("results", [])
            count = len(items) if isinstance(items, list) else len(texts)
            payload.setdefault("count", count)
            payload.setdefault("backend", backend_name)
            payload.setdefault("total_latency_ms", elapsed_ms)
            payload.setdefault(
                "avg_latency_ms",
                round(elapsed_ms / count, 2) if count else 0.0,
            )
            return payload

        if isinstance(raw, list):
            count = len(raw)
            normalized_items: list[dict[str, Any]] = []
            for item in raw:
                if isinstance(item, dict):
                    copied = dict(item)
                    copied.setdefault(
                        "label", "positive" if _is_positive_result(copied) else "negative"
                    )
                    copied.setdefault("backend", backend_name)
                    normalized_items.append(copied)
            return {
                "results": normalized_items,
                "count": count,
                "backend": backend_name,
                "total_latency_ms": elapsed_ms,
                "avg_latency_ms": round(elapsed_ms / count, 2) if count else 0.0,
            }

        raise SentimentClientError(
            "Direct predictor.predict_batch() returned unexpected result type."
        )


def _is_valid_jsonrpc_id(value: Any) -> bool:
    return value is None or (isinstance(value, (str, int)) and not isinstance(value, bool))


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def _tool_success(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False),
            }
        ],
        "structuredContent": payload,
        "isError": False,
    }


def _tool_error(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


class McpStdioServer:
    """Newline-delimited JSON-RPC 2.0 MCP server operating over stdio streams."""

    def __init__(
        self,
        client: SentimentClient,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
    ) -> None:
        self.client = client
        self.input_stream = input_stream if input_stream is not None else sys.stdin
        self.output_stream = output_stream if output_stream is not None else sys.stdout

    def _validate_single_args(self, arguments: dict[str, Any]) -> tuple[str | None, str | None]:
        extra = set(arguments.keys()) - {"text"}
        if extra:
            return None, f"Unexpected argument(s): {', '.join(sorted(extra))}."

        if "text" not in arguments:
            return None, "Missing required argument 'text'."

        text = arguments["text"]
        if not isinstance(text, str):
            return None, "Invalid argument 'text': expected a string."
        if not text.strip():
            return None, "Invalid argument 'text': must be a non-empty Korean string."
        if len(text) > MAX_TEXT_LENGTH:
            return (
                None,
                f"Invalid argument 'text': length {len(text)} exceeds maximum "
                f"of {MAX_TEXT_LENGTH} characters.",
            )
        return text, None

    def _validate_batch_args(
        self, arguments: dict[str, Any]
    ) -> tuple[list[str] | None, str | None]:
        extra = set(arguments.keys()) - {"texts"}
        if extra:
            return None, f"Unexpected argument(s): {', '.join(sorted(extra))}."

        if "texts" not in arguments:
            return None, "Missing required argument 'texts'."

        texts = arguments["texts"]
        if not isinstance(texts, list):
            return None, "Invalid argument 'texts': expected an array of strings."
        if len(texts) < 1:
            return None, "Invalid argument 'texts': must contain at least 1 text."
        if len(texts) > MAX_BATCH_SIZE:
            return (
                None,
                f"Invalid argument 'texts': batch size {len(texts)} exceeds maximum "
                f"of {MAX_BATCH_SIZE}. Split into batches of at most {MAX_BATCH_SIZE}.",
            )

        for idx, item in enumerate(texts):
            if not isinstance(item, str):
                return None, f"Invalid argument 'texts[{idx}]': expected a string."
            if not item.strip():
                return (
                    None,
                    f"Invalid argument 'texts[{idx}]': must be a non-empty string.",
                )
            if len(item) > MAX_TEXT_LENGTH:
                return (
                    None,
                    f"Invalid argument 'texts[{idx}]': length {len(item)} exceeds maximum "
                    f"of {MAX_TEXT_LENGTH} characters.",
                )
        return texts, None

    def _handle_initialize(self, req_id: Any, params: Any) -> dict[str, Any]:
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: expected JSON object for initialize.",
            )

        client_version = params.get("protocolVersion")
        protocol_version = (
            client_version
            if isinstance(client_version, str) and client_version in SUPPORTED_PROTOCOL_VERSIONS
            else DEFAULT_PROTOCOL_VERSION
        )
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": protocol_version,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": SERVER_VERSION,
                },
            },
        )

    def _handle_tools_list(self, req_id: Any, params: Any) -> dict[str, Any]:
        if params is not None and not isinstance(params, dict):
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: expected JSON object for tools/list.",
            )
        return _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

    def _handle_tools_call(self, req_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: expected JSON object for tools/call.",
            )

        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: missing or invalid tool 'name'.",
            )

        if tool_name not in KNOWN_TOOLS:
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                f"Unknown tool: {tool_name}",
            )

        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return _jsonrpc_result(
                req_id,
                _tool_error("Invalid tool arguments: expected a JSON object."),
            )

        try:
            if tool_name == TOOL_CLASSIFY_SINGLE:
                text, validation_error = self._validate_single_args(arguments)
                if validation_error is not None or text is None:
                    return _jsonrpc_result(
                        req_id, _tool_error(validation_error or "Invalid 'text' argument.")
                    )
                payload = self.client.predict(text)
                return _jsonrpc_result(req_id, _tool_success(payload))

            if tool_name == TOOL_CLASSIFY_BATCH:
                texts, validation_error = self._validate_batch_args(arguments)
                if validation_error is not None or texts is None:
                    return _jsonrpc_result(
                        req_id, _tool_error(validation_error or "Invalid 'texts' argument.")
                    )
                raw_payload = self.client.predict_batch(texts)
                enriched = _enrich_batch_payload(raw_payload)
                return _jsonrpc_result(req_id, _tool_success(enriched))

            # TOOL_HEALTH
            if arguments:
                extra = ", ".join(sorted(arguments.keys()))
                return _jsonrpc_result(
                    req_id,
                    _tool_error(
                        f"Unexpected argument(s) for {TOOL_HEALTH}: {extra}. "
                        "This tool accepts no arguments."
                    ),
                )
            payload = self.client.health()
            return _jsonrpc_result(req_id, _tool_success(payload))
        except SentimentClientError as exc:
            logger.warning("Tool '%s' failed: %s", tool_name, exc)
            return _jsonrpc_result(req_id, _tool_error(str(exc)))
        except Exception as exc:
            logger.exception("Unexpected error while executing tool '%s'", tool_name)
            return _jsonrpc_result(
                req_id,
                _tool_error(f"Unexpected error executing '{tool_name}': {exc}"),
            )

    def handle_request(self, message: Any) -> dict[str, Any] | None:
        """Process a decoded JSON-RPC payload and return a response dict or None."""
        if not isinstance(message, dict):
            return _jsonrpc_error(
                None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: expected a JSON object.",
            )

        has_id = "id" in message
        raw_id = message.get("id")
        if has_id and not _is_valid_jsonrpc_id(raw_id):
            return _jsonrpc_error(
                None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'id' must be a string, integer, or null.",
            )

        req_id = raw_id if has_id else None

        if message.get("jsonrpc") != "2.0":
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'jsonrpc' must be '2.0'.",
            )

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: missing or invalid 'method'.",
            )

        # JSON-RPC 2.0 notifications omit "id" and must not receive a response.
        if not has_id:
            if method == "notifications/initialized":
                logger.info("MCP client initialized.")
            else:
                logger.debug("Ignoring notification: %s", method)
            return None

        params = message.get("params")
        if method == "initialize":
            return self._handle_initialize(req_id, params)
        if method == "ping":
            return _jsonrpc_result(req_id, {})
        if method == "tools/list":
            return self._handle_tools_list(req_id, params)
        if method == "tools/call":
            return self._handle_tools_call(req_id, params)

        return _jsonrpc_error(
            req_id,
            JSONRPC_METHOD_NOT_FOUND,
            f"Method not found: {method}",
        )

    def handle_message(self, raw_line: str) -> dict[str, Any] | None:
        """Parse one line of JSON-RPC input and return a response dict or None."""
        stripped = raw_line.strip()
        if not stripped:
            return None

        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return _jsonrpc_error(
                None,
                JSONRPC_PARSE_ERROR,
                f"Parse error: {exc.msg}",
            )

        return self.handle_request(decoded)

    def _write_response(self, response: dict[str, Any]) -> None:
        encoded = json.dumps(response, ensure_ascii=False, separators=(",", ":"))
        self.output_stream.write(encoded + "\n")
        self.output_stream.flush()

    def serve_forever(self) -> None:
        """Read newline-delimited JSON-RPC messages until EOF."""
        for raw_line in self.input_stream:
            response = self.handle_message(raw_line)
            if response is not None:
                self._write_response(response)


def _env_timeout() -> float:
    raw = os.getenv("KOBERT_API_TIMEOUT")
    if not raw:
        return DEFAULT_API_TIMEOUT
    try:
        value = float(raw)
        return value if value > 0 else DEFAULT_API_TIMEOUT
    except ValueError:
        return DEFAULT_API_TIMEOUT


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stdio MCP server for local KoBERT Korean sentiment classification "
            "(pure Python stdlib in default HTTP mode)."
        )
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("KOBERT_API_URL", DEFAULT_API_URL),
        help=(
            "Base URL of the local KoBERT FastAPI server "
            f"(default: env KOBERT_API_URL or {DEFAULT_API_URL})."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=_env_timeout(),
        help=(
            "HTTP request timeout in seconds for API mode "
            f"(default: env KOBERT_API_TIMEOUT or {DEFAULT_API_TIMEOUT})."
        ),
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        default=os.getenv("KOBERT_MCP_MODE", "").strip().lower() == "direct",
        help=(
            "Run SentimentPredictor in-process instead of calling the HTTP API "
            "(also enabled by KOBERT_MCP_MODE=direct)."
        ),
    )
    parser.add_argument(
        "--model-dir",
        default=os.getenv("MODEL_DIR"),
        help="Optional model directory passed to SentimentPredictor in --direct mode.",
    )
    parser.add_argument(
        "--backend",
        default=os.getenv("INFERENCE_BACKEND"),
        help=(
            "Optional inference backend passed to SentimentPredictor in --direct mode "
            "(e.g. auto, onnx-int8, onnx-fp32, pytorch)."
        ),
    )
    return parser.parse_args(argv)


def build_client(args: argparse.Namespace) -> SentimentClient:
    if args.direct:
        return DirectSentimentClient(model_dir=args.model_dir, backend=args.backend)
    return SentimentApiClient(api_url=args.api_url, timeout=args.timeout)


def _configure_logging() -> None:
    level_name = os.getenv("KOBERT_MCP_LOG_LEVEL", "WARNING").upper()
    level = getattr(logging, level_name, logging.WARNING)
    logging.basicConfig(
        stream=sys.stderr,
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    _configure_logging()

    try:
        args = parse_args(argv)
        client = build_client(args)
    except ValueError as exc:
        logger.error("Invalid configuration: %s", exc)
        return 2

    mode = "direct" if args.direct else f"http ({args.api_url})"
    logger.info("Starting %s v%s in %s mode.", SERVER_NAME, SERVER_VERSION, mode)

    server = McpStdioServer(client=client)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Interrupted; shutting down %s.", SERVER_NAME)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
