"""Deterministic offline API tests for FastAPI ``app.py`` and ``schemas.py``."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app import AppSettings, create_app
from model import SentimentPredictor
from tests.conftest import FakeInferenceBackend


def test_index_returns_html(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    predictor, _ = make_predictor()
    app = create_app(predictor=predictor)
    with TestClient(app) as client:
        resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "KoBERT Sentiment Analysis" in resp.text


def test_health_loaded_and_unloaded(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    settings = AppSettings(max_batch_size=16, max_seq_len=32, max_text_length=500)
    predictor, _ = make_predictor(seq_len=24, backend_name="onnx-int8")
    app = create_app(predictor=predictor, settings=settings)

    with TestClient(app) as client:
        loaded_resp = client.get("/health")
        assert loaded_resp.status_code == 200
        assert loaded_resp.json() == {
            "status": "ok",
            "model_loaded": True,
            "backend": "onnx-int8",
            "max_batch_size": 16,
            "max_seq_len": 24,
        }

        # Simulate unloaded model state without triggering lifespan download
        app.state.predictor = None
        unloaded_resp = client.get("/health")
        assert unloaded_resp.status_code == 200
        assert unloaded_resp.json() == {
            "status": "degraded",
            "model_loaded": False,
            "backend": None,
            "max_batch_size": 16,
            "max_seq_len": 32,
        }


def test_predict_form_data_and_json_variants(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    predictor, backend = make_predictor(scores=[0.93], backend_name="onnx-int8")
    app = create_app(predictor=predictor)

    expected_keys = {
        "text",
        "sentiment",
        "label",
        "confidence",
        "raw_score",
        "latency_ms",
        "backend",
    }
    text = "오늘 기분이 좋다"

    with TestClient(app) as client:
        # 1. Legacy form field: input_data
        form_resp = client.post("/predict", data={"input_data": text})
        assert form_resp.status_code == 200
        body = form_resp.json()
        assert set(body.keys()) == expected_keys
        assert body["text"] == text
        assert body["sentiment"] == "긍정"
        assert body["label"] == "positive"
        assert body["confidence"] == 93.0
        assert body["raw_score"] == 0.93
        assert body["backend"] == "onnx-int8"
        assert body["latency_ms"] >= 0.0

        # 2. Form field alias: text
        form_text_resp = client.post("/predict", data={"text": text})
        assert form_text_resp.status_code == 200
        assert form_text_resp.json()["text"] == text

        # 3. JSON with `text`
        json_text_resp = client.post("/predict", json={"text": text})
        assert json_text_resp.status_code == 200
        assert set(json_text_resp.json().keys()) == expected_keys
        assert json_text_resp.json()["label"] == "positive"

        # 4. JSON with legacy `input_data`
        json_legacy_resp = client.post("/predict", json={"input_data": text})
        assert json_legacy_resp.status_code == 200
        assert json_legacy_resp.json()["text"] == text

    assert backend.call_count == 4


@pytest.mark.parametrize(
    ("kwargs",),
    [
        ({"data": {"input_data": ""}},),
        ({"data": {"input_data": "   \t\n "}},),
        ({"json": {"text": ""}},),
        ({"json": {"text": "   "}},),
        ({"json": {"input_data": " \n "}},),
    ],
)
def test_predict_empty_or_whitespace_returns_400(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
    kwargs: dict,
) -> None:
    predictor, backend = make_predictor()
    app = create_app(predictor=predictor)

    with TestClient(app) as client:
        resp = client.post("/predict", **kwargs)

    assert resp.status_code == 400
    assert backend.call_count == 0


def test_predict_over_length_returns_422(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    predictor, backend = make_predictor()
    settings = AppSettings(max_text_length=20)
    app = create_app(predictor=predictor, settings=settings)
    too_long = "가" * 21

    with TestClient(app) as client:
        json_resp = client.post("/predict", json={"text": too_long})
        form_resp = client.post("/predict", data={"input_data": too_long})

    assert json_resp.status_code == 422
    assert form_resp.status_code == 422
    assert backend.call_count == 0


def test_predict_malformed_json_and_missing_fields(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    predictor, backend = make_predictor()
    app = create_app(predictor=predictor)

    with TestClient(app) as client:
        malformed = client.post(
            "/predict",
            content=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        empty_json = client.post(
            "/predict",
            content=b"",
            headers={"Content-Type": "application/json"},
        )
        list_json = client.post(
            "/predict",
            content=b'["not-an-object"]',
            headers={"Content-Type": "application/json"},
        )
        missing_json = client.post("/predict", json={})
        missing_form = client.post("/predict", data={"other": "값"})

    assert malformed.status_code == 400
    assert empty_json.status_code == 400
    assert list_json.status_code == 422
    assert missing_json.status_code == 422
    assert missing_form.status_code == 422
    assert backend.call_count == 0


def test_predict_unloaded_predictor_returns_503(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    predictor, _ = make_predictor()
    app = create_app(predictor=predictor)

    with TestClient(app) as client:
        app.state.predictor = None
        resp_json = client.post("/predict", json={"text": "오늘 기분이 좋다"})
        resp_form = client.post("/predict", data={"input_data": "오늘 기분이 좋다"})

    assert resp_json.status_code == 503
    assert resp_form.status_code == 503


def test_predict_batch_valid_single_batched_call(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    predictor, backend = make_predictor(
        scores=[0.96, 0.08, 0.85],
        seq_len=16,
        backend_name="onnx-int8",
    )
    app = create_app(predictor=predictor)
    texts = [
        "오늘 날씨가 정말 좋아서 기분이 좋습니다",
        "배송이 너무 늦어서 실망입니다",
        "이 영화 진짜 재미있다",
    ]

    with TestClient(app) as client:
        resp = client.post("/predict/batch", json={"texts": texts})

    assert resp.status_code == 200
    assert backend.call_count == 1
    assert backend.calls[0]["input_ids"].shape == (3, 16)

    payload = resp.json()
    assert set(payload.keys()) == {
        "results",
        "count",
        "backend",
        "total_latency_ms",
        "avg_latency_ms",
    }
    assert payload["count"] == 3
    assert payload["backend"] == "onnx-int8"
    assert payload["total_latency_ms"] >= 0.0
    assert payload["avg_latency_ms"] >= 0.0
    assert [item["label"] for item in payload["results"]] == ["positive", "negative", "positive"]
    assert [item["sentiment"] for item in payload["results"]] == ["긍정", "부정", "긍정"]
    assert [item["text"] for item in payload["results"]] == texts


def test_predict_batch_validation_errors(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    predictor, backend = make_predictor()
    settings = AppSettings(max_batch_size=3, max_text_length=20)
    app = create_app(predictor=predictor, settings=settings)

    with TestClient(app) as client:
        empty_list = client.post("/predict/batch", json={"texts": []})
        exceeds_batch = client.post(
            "/predict/batch",
            json={"texts": ["하나", "둘", "셋", "넷"]},
        )
        contains_whitespace = client.post(
            "/predict/batch",
            json={"texts": ["오늘 기분이 좋다", "   "]},
        )
        contains_over_length = client.post(
            "/predict/batch",
            json={"texts": ["정상 문장", "가" * 21]},
        )
        malformed = client.post(
            "/predict/batch",
            content=b"{bad json",
            headers={"Content-Type": "application/json"},
        )

    assert empty_list.status_code == 422
    assert exceeds_batch.status_code == 422
    assert contains_whitespace.status_code == 422
    assert contains_over_length.status_code == 422
    assert malformed.status_code == 422
    assert backend.call_count == 0


def test_predict_batch_unloaded_predictor_returns_503(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    predictor, _ = make_predictor()
    app = create_app(predictor=predictor)

    with TestClient(app) as client:
        app.state.predictor = None
        resp = client.post("/predict/batch", json={"texts": ["오늘 기분이 좋다"]})

    assert resp.status_code == 503


def test_app_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_BACKEND", "onnx-fp32")
    monkeypatch.setenv("MAX_BATCH_SIZE", "12")
    monkeypatch.setenv("MAX_SEQ_LEN", "48")
    monkeypatch.setenv("MAX_TEXT_LENGTH", "256")
    monkeypatch.setenv("ORT_INTRA_OP_THREADS", "4")

    settings = AppSettings.from_env()
    assert settings.inference_backend == "onnx-fp32"
    assert settings.max_batch_size == 12
    assert settings.max_seq_len == 48
    assert settings.max_text_length == 256
    assert settings.ort_intra_op_threads == 4


def test_app_settings_ort_threads_zero_means_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORT_INTRA_OP_THREADS", "0")
    settings = AppSettings.from_env()
    assert settings.ort_intra_op_threads is None

    monkeypatch.setenv("ORT_INTRA_OP_THREADS", "-1")
    with pytest.raises(ValueError, match="ORT_INTRA_OP_THREADS"):
        AppSettings.from_env()
