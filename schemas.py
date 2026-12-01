"""Pydantic v2 request and response schemas for the KoBERT Sentiment API."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

DEFAULT_MAX_BATCH_SIZE = 64
DEFAULT_MAX_TEXT_LENGTH = 1000
DEFAULT_MAX_SEQ_LEN = 32


def _read_positive_int_env(env_var: str, default: int) -> int:
    raw = os.getenv(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else default


def get_max_batch_size() -> int:
    """Return runtime MAX_BATCH_SIZE from environment or default."""
    return _read_positive_int_env("MAX_BATCH_SIZE", DEFAULT_MAX_BATCH_SIZE)


def get_max_text_length() -> int:
    """Return runtime MAX_TEXT_LENGTH from environment or default."""
    return _read_positive_int_env("MAX_TEXT_LENGTH", DEFAULT_MAX_TEXT_LENGTH)


def get_max_seq_len() -> int:
    """Return runtime MAX_SEQ_LEN from environment or default."""
    return _read_positive_int_env("MAX_SEQ_LEN", DEFAULT_MAX_SEQ_LEN)


def _resolve_limit(info: ValidationInfo | None, key: str, fallback: int) -> int:
    if info is not None and isinstance(info.context, dict) and key in info.context:
        limit = info.context[key]
        if isinstance(limit, int) and limit > 0:
            return limit
    return fallback


def validate_text(
    text: str,
    max_length: int | None = None,
    *,
    field_label: str = "text",
) -> str:
    """Validate a single input text for non-emptiness and maximum character length."""
    if not isinstance(text, str):
        raise ValueError(f"{field_label} must be a string")
    if not text.strip():
        raise ValueError(f"{field_label} must not be empty or whitespace-only")
    limit = max_length if max_length is not None else get_max_text_length()
    if len(text) > limit:
        raise ValueError(
            f"{field_label} length ({len(text)}) exceeds maximum allowed length ({limit})"
        )
    return text


class PredictRequest(BaseModel):
    """Single-text prediction request supporting both `text` and legacy `input_data`."""

    text: str | None = Field(
        default=None,
        description="Korean text to analyze.",
        examples=["오늘 날씨가 정말 좋아서 기분이 좋습니다"],
    )
    input_data: str | None = Field(
        default=None,
        description="Legacy alias for `text` (backwards-compatible with form clients).",
        examples=["오늘 날씨가 정말 좋아서 기분이 좋습니다"],
    )

    @model_validator(mode="after")
    def _resolve_and_validate(self, info: ValidationInfo) -> PredictRequest:
        resolved = self.text if self.text is not None else self.input_data
        if resolved is None:
            raise ValueError("Either 'text' or 'input_data' must be provided")
        max_length = _resolve_limit(info, "max_text_length", get_max_text_length())
        validate_text(resolved, max_length=max_length, field_label="text")
        self.text = resolved
        return self

    @property
    def resolved_text(self) -> str:
        """Return the validated input text."""
        assert self.text is not None
        return self.text


class SentimentItem(BaseModel):
    """Sentiment prediction result for a single Korean sentence."""

    text: str
    sentiment: Literal["긍정", "부정"]
    label: Literal["positive", "negative"]
    confidence: float
    raw_score: float


class PredictResponse(SentimentItem):
    """Single-text prediction response with latency and backend metadata."""

    latency_ms: float = Field(..., ge=0.0)
    backend: str


class BatchPredictRequest(BaseModel):
    """Batch sentiment prediction request."""

    texts: list[str] = Field(
        ...,
        description="Non-empty list of Korean texts to analyze.",
        examples=[
            [
                "오늘 날씨가 정말 좋아서 기분이 좋습니다",
                "배송이 너무 늦어서 실망입니다",
            ]
        ],
    )

    @field_validator("texts")
    @classmethod
    def _validate_texts(cls, texts: list[str], info: ValidationInfo) -> list[str]:
        if not texts:
            raise ValueError("texts must not be empty")

        max_batch_size = _resolve_limit(info, "max_batch_size", get_max_batch_size())
        if len(texts) > max_batch_size:
            raise ValueError(
                f"Batch size ({len(texts)}) exceeds maximum allowed batch size ({max_batch_size})"
            )

        max_text_length = _resolve_limit(info, "max_text_length", get_max_text_length())
        for idx, item in enumerate(texts):
            validate_text(item, max_length=max_text_length, field_label=f"texts[{idx}]")

        return texts


class BatchPredictResponse(BaseModel):
    """Batch sentiment prediction response."""

    results: list[SentimentItem]
    count: int = Field(..., ge=0)
    backend: str
    total_latency_ms: float = Field(..., ge=0.0)
    avg_latency_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """Service health and runtime configuration snapshot."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    backend: str | None = None
    max_batch_size: int = Field(..., ge=1)
    max_seq_len: int = Field(..., ge=1)
