"""KoBERT Sentiment Analysis API Server."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from schemas import (
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MAX_TEXT_LENGTH,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"


def _env_optional_str(name: str) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def _env_positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw.strip())
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _env_optional_positive_int(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    value = int(raw.strip())
    if value == 0:
        return None
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer (0 = auto), got {value}")
    return value


class AppSettings(BaseModel):
    """Runtime configuration loaded from environment variables."""

    model_repo: str = Field(
        default_factory=lambda: os.getenv("MODEL_REPO", "HyeonSang/kobert-sentiment")
    )
    inference_backend: str = Field(default_factory=lambda: os.getenv("INFERENCE_BACKEND", "auto"))
    model_dir: str = Field(default_factory=lambda: os.getenv("MODEL_DIR", "models"))
    onnx_model_path: str | None = Field(
        default_factory=lambda: _env_optional_str("ONNX_MODEL_PATH")
    )
    max_seq_len: int = Field(
        default_factory=lambda: _env_positive_int("MAX_SEQ_LEN", DEFAULT_MAX_SEQ_LEN),
        ge=1,
    )
    max_batch_size: int = Field(
        default_factory=lambda: _env_positive_int("MAX_BATCH_SIZE", DEFAULT_MAX_BATCH_SIZE),
        ge=1,
    )
    max_text_length: int = Field(
        default_factory=lambda: _env_positive_int("MAX_TEXT_LENGTH", DEFAULT_MAX_TEXT_LENGTH),
        ge=1,
    )
    ort_intra_op_threads: int | None = Field(
        default_factory=lambda: _env_optional_positive_int("ORT_INTRA_OP_THREADS"),
        ge=1,
    )

    @classmethod
    def from_env(cls) -> AppSettings:
        """Instantiate settings from the current process environment."""
        return cls()


def _sanitize_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Return JSON-serializable error dicts suitable for RequestValidationError."""
    sanitized: list[dict[str, Any]] = []
    for err in exc.errors(include_url=False):
        item = dict(err)
        ctx = item.get("ctx")
        if isinstance(ctx, dict):
            item["ctx"] = {k: str(v) if isinstance(v, BaseException) else v for k, v in ctx.items()}
        sanitized.append(item)
    return sanitized


def _empty_input_response() -> JSONResponse:
    return JSONResponse(
        {"detail": "input text must not be empty", "error": "input_data is empty"},
        status_code=400,
    )


_PREDICT_OPENAPI_EXTRA: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": PredictRequest.model_json_schema(),
                "examples": {
                    "text": {
                        "summary": "JSON with text field",
                        "value": {"text": "오늘 날씨가 정말 좋아서 기분이 좋습니다"},
                    },
                    "input_data": {
                        "summary": "JSON with legacy input_data alias",
                        "value": {"input_data": "배송이 너무 늦어서 실망입니다"},
                    },
                },
            },
            "application/x-www-form-urlencoded": {
                "schema": {
                    "type": "object",
                    "required": ["input_data"],
                    "properties": {
                        "input_data": {
                            "type": "string",
                            "description": "Korean text to analyze (legacy form field).",
                        }
                    },
                }
            },
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["input_data"],
                    "properties": {
                        "input_data": {
                            "type": "string",
                            "description": "Korean text to analyze (multipart form field).",
                        }
                    },
                }
            },
        },
    }
}

_BATCH_PREDICT_OPENAPI_EXTRA: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": BatchPredictRequest.model_json_schema(),
            }
        },
    }
}


def create_app(
    predictor: Any = None,
    settings: AppSettings | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with optional predictor DI."""
    app_settings = settings if settings is not None else AppSettings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if predictor is not None:
            application.state.predictor = predictor
            yield
            return

        from model import SentimentPredictor

        logger.info("Loading model (backend=%s)...", app_settings.inference_backend)
        loaded_predictor = SentimentPredictor(
            model_repo=app_settings.model_repo,
            seq_len=app_settings.max_seq_len,
            backend=app_settings.inference_backend,
            model_dir=app_settings.model_dir,
            onnx_model_path=app_settings.onnx_model_path,
            intra_op_num_threads=app_settings.ort_intra_op_threads,
        )
        application.state.predictor = loaded_predictor
        logger.info(
            "Model loaded (backend=%s, seq_len=%d). Server ready.",
            loaded_predictor.backend_name,
            loaded_predictor.seq_len,
        )
        try:
            yield
        finally:
            application.state.predictor = None

    application = FastAPI(
        title="KoBERT Sentiment Analysis",
        description="한국어 문장 감정 분석 API (긍정/부정)",
        version="3.0.0",
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.predictor = predictor

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(INDEX_HTML_PATH.read_text(encoding="utf-8"))

    @application.post(
        "/predict",
        response_model=PredictResponse,
        openapi_extra=_PREDICT_OPENAPI_EXTRA,
    )
    async def predict(request: Request) -> PredictResponse | JSONResponse:
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        validation_context = {"max_text_length": app_settings.max_text_length}

        if content_type == "application/json" or content_type.endswith("+json"):
            raw_bytes = await request.body()
            if not raw_bytes:
                return JSONResponse(
                    {"detail": "Invalid JSON payload", "error": "Invalid JSON payload"},
                    status_code=400,
                )
            try:
                body = json.loads(raw_bytes)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return JSONResponse(
                    {"detail": "Invalid JSON payload", "error": "Invalid JSON payload"},
                    status_code=400,
                )
            if not isinstance(body, dict):
                raise RequestValidationError(
                    [
                        {
                            "type": "model_type",
                            "loc": ("body",),
                            "msg": "Input should be a valid JSON object",
                            "input": body,
                        }
                    ]
                )

            raw_value = body.get("text") if body.get("text") is not None else body.get("input_data")
            if isinstance(raw_value, str) and not raw_value.strip():
                return _empty_input_response()

            try:
                parsed = PredictRequest.model_validate(body, context=validation_context)
            except ValidationError as exc:
                raise RequestValidationError(_sanitize_validation_errors(exc)) from exc
            text = parsed.resolved_text
        else:
            form = await request.form()
            if "input_data" in form:
                raw_field = form["input_data"]
            elif "text" in form:
                raw_field = form["text"]
            else:
                raise RequestValidationError(
                    [
                        {
                            "type": "missing",
                            "loc": ("body", "input_data"),
                            "msg": "Field required",
                            "input": None,
                        }
                    ]
                )

            if not isinstance(raw_field, str):
                raise RequestValidationError(
                    [
                        {
                            "type": "string_type",
                            "loc": ("body", "input_data"),
                            "msg": "Input should be a valid string",
                            "input": str(raw_field),
                        }
                    ]
                )

            if not raw_field.strip():
                return _empty_input_response()

            try:
                parsed = PredictRequest.model_validate(
                    {"input_data": raw_field},
                    context=validation_context,
                )
            except ValidationError as exc:
                raise RequestValidationError(_sanitize_validation_errors(exc)) from exc
            text = parsed.resolved_text

        active_predictor = getattr(application.state, "predictor", None)
        if active_predictor is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        result = active_predictor.predict(text)
        return PredictResponse.model_validate(result)

    @application.post(
        "/predict/batch",
        response_model=BatchPredictResponse,
        openapi_extra=_BATCH_PREDICT_OPENAPI_EXTRA,
    )
    async def predict_batch(request: Request) -> BatchPredictResponse:
        raw_bytes = await request.body()
        try:
            body = json.loads(raw_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RequestValidationError(
                [
                    {
                        "type": "json_invalid",
                        "loc": ("body",),
                        "msg": "JSON decode error",
                        "input": raw_bytes.decode("utf-8", errors="replace"),
                    }
                ]
            ) from exc

        validation_context = {
            "max_batch_size": app_settings.max_batch_size,
            "max_text_length": app_settings.max_text_length,
        }
        try:
            parsed = BatchPredictRequest.model_validate(body, context=validation_context)
        except ValidationError as exc:
            raise RequestValidationError(_sanitize_validation_errors(exc)) from exc

        active_predictor = getattr(application.state, "predictor", None)
        if active_predictor is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        result = active_predictor.predict_batch(parsed.texts)
        return BatchPredictResponse.model_validate(result)

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        active_predictor = getattr(application.state, "predictor", None)
        loaded = active_predictor is not None
        return HealthResponse(
            status="ok" if loaded else "degraded",
            model_loaded=loaded,
            backend=active_predictor.backend_name if loaded else None,
            max_batch_size=app_settings.max_batch_size,
            max_seq_len=active_predictor.seq_len if loaded else app_settings.max_seq_len,
        )

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
