"""Deterministic offline tests for ``backends.py`` and ``model.SentimentPredictor``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest

import model as model_module
from backends import InferenceBackend, OnnxRuntimeBackend, _map_keras_h5_key
from model import (
    DEFAULT_ONNX_FP32_FILENAME,
    DEFAULT_ONNX_INT8_FILENAME,
    SentimentPredictor,
)
from tests.conftest import FakeInferenceBackend, SyntheticSpArtifacts
from tokenizer import KoBertTokenizer


def test_fake_backend_satisfies_protocol(
    fake_backend_factory: Callable[..., FakeInferenceBackend],
) -> None:
    backend = fake_backend_factory()
    assert isinstance(backend, InferenceBackend)


@pytest.mark.parametrize(
    ("raw_score", "expected_sentiment", "expected_label", "expected_confidence"),
    [
        (0.9236, "긍정", "positive", 92.36),
        (0.5, "긍정", "positive", 50.0),
        (0.4999, "부정", "negative", 50.01),
        (0.0712, "부정", "negative", 92.88),
    ],
)
def test_predictor_single_positive_negative_and_boundary(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
    raw_score: float,
    expected_sentiment: str,
    expected_label: str,
    expected_confidence: float,
) -> None:
    predictor, backend = make_predictor(scores=[raw_score], seq_len=16, backend_name="onnx-int8")
    text = "오늘 기분이 좋다"

    result = predictor.predict(text)

    assert backend.call_count == 1
    assert backend.calls[0]["input_ids"].shape == (1, 16)
    assert backend.calls[0]["dtypes"] == (np.int64, np.int64, np.int64)
    assert result["text"] == text
    assert result["sentiment"] == expected_sentiment
    assert result["label"] == expected_label
    assert result["confidence"] == expected_confidence
    assert result["raw_score"] == round(raw_score, 4)
    assert result["backend"] == "onnx-int8"
    assert isinstance(result["latency_ms"], float)
    assert result["latency_ms"] >= 0.0


def test_predictor_batch_executes_single_backend_call(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    scores = [0.95, 0.12, 0.5]
    predictor, backend = make_predictor(scores=scores, seq_len=20, backend_name="onnx-int8")
    texts = [
        "오늘 날씨가 정말 좋아서 기분이 좋습니다",
        "서비스가 너무 느려서 화가 납니다",
        "이 영화 진짜 재미있다",
    ]

    output = predictor.predict_batch(texts)

    # Batched inference must execute ONE single call to backend.predict_scores
    assert backend.call_count == 1
    assert backend.calls[0]["input_ids"].shape == (3, 20)
    assert backend.calls[0]["attention_mask"].shape == (3, 20)
    assert backend.calls[0]["token_type_ids"].shape == (3, 20)
    assert backend.calls[0]["dtypes"] == (np.int64, np.int64, np.int64)

    assert output["count"] == 3
    assert output["backend"] == "onnx-int8"
    assert isinstance(output["total_latency_ms"], float)
    assert output["total_latency_ms"] >= 0.0
    assert isinstance(output["avg_latency_ms"], float)
    assert output["avg_latency_ms"] >= 0.0
    assert len(output["results"]) == 3

    assert output["results"][0] == {
        "text": texts[0],
        "sentiment": "긍정",
        "label": "positive",
        "confidence": 95.0,
        "raw_score": 0.95,
    }
    assert output["results"][1] == {
        "text": texts[1],
        "sentiment": "부정",
        "label": "negative",
        "confidence": 88.0,
        "raw_score": 0.12,
    }
    assert output["results"][2] == {
        "text": texts[2],
        "sentiment": "긍정",
        "label": "positive",
        "confidence": 50.0,
        "raw_score": 0.5,
    }


def test_predictor_batch_empty_raises_value_error(
    make_predictor: Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]],
) -> None:
    predictor, backend = make_predictor()
    with pytest.raises(ValueError, match="texts must not be empty"):
        predictor.predict_batch([])
    assert backend.call_count == 0


def test_predictor_invalid_backend_and_mask_mode(
    synthetic_tokenizer: KoBertTokenizer,
    fake_backend_factory: Callable[..., FakeInferenceBackend],
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Unsupported backend"):
        SentimentPredictor(
            backend="not-a-backend",
            model_dir=tmp_path,
            tokenizer=synthetic_tokenizer,
        )

    with pytest.raises(ValueError, match="Unsupported mask_mode"):
        SentimentPredictor(
            mask_mode="invalid",
            tokenizer=synthetic_tokenizer,
            inference_backend=fake_backend_factory(),
        )


@pytest.mark.parametrize("backend_name", ["onnx-int8", "onnx-fp32"])
def test_predictor_missing_onnx_raises_actionable_file_not_found(
    synthetic_tokenizer: KoBertTokenizer,
    tmp_path: Path,
    backend_name: str,
) -> None:
    with pytest.raises(FileNotFoundError, match=r"export_onnx\.py"):
        SentimentPredictor(
            backend=backend_name,
            model_dir=tmp_path,
            tokenizer=synthetic_tokenizer,
        )


def test_predictor_auto_backend_selection_priority(
    synthetic_tokenizer: KoBertTokenizer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[tuple[str, dict[str, Any]]] = []

    class _StubOnnxBackend:
        def __init__(self, model_path: Path, precision: str, intra_op_num_threads: int | None):
            self.backend_name = f"onnx-{precision}"
            created.append(
                (
                    "onnx",
                    {
                        "model_path": Path(model_path),
                        "precision": precision,
                        "threads": intra_op_num_threads,
                    },
                )
            )

        def predict_scores(
            self,
            input_ids: np.ndarray,
            attention_mask: np.ndarray,
            token_type_ids: np.ndarray,
        ) -> np.ndarray:
            return np.full((input_ids.shape[0],), 0.9, dtype=np.float32)

    class _StubPyTorchBackend:
        def __init__(self, model_repo: str, model_dir: Path):
            self.backend_name = "pytorch-fp32"
            created.append(("pytorch", {"model_repo": model_repo, "model_dir": Path(model_dir)}))

        def predict_scores(
            self,
            input_ids: np.ndarray,
            attention_mask: np.ndarray,
            token_type_ids: np.ndarray,
        ) -> np.ndarray:
            return np.full((input_ids.shape[0],), 0.9, dtype=np.float32)

    monkeypatch.setattr(model_module, "OnnxRuntimeBackend", _StubOnnxBackend)
    monkeypatch.setattr(model_module, "PyTorchBackend", _StubPyTorchBackend)

    # 1. Empty model_dir -> falls back to PyTorchBackend
    pred_pt = SentimentPredictor(
        backend="auto",
        model_dir=tmp_path,
        tokenizer=synthetic_tokenizer,
    )
    assert pred_pt.backend_name == "pytorch-fp32"
    assert created[-1][0] == "pytorch"

    # 2. Only FP32 exists -> picks onnx-fp32
    fp32_file = tmp_path / DEFAULT_ONNX_FP32_FILENAME
    fp32_file.write_bytes(b"stub-fp32")
    pred_fp32 = SentimentPredictor(
        backend="auto",
        model_dir=tmp_path,
        intra_op_num_threads=2,
        tokenizer=synthetic_tokenizer,
    )
    assert pred_fp32.backend_name == "onnx-fp32"
    assert created[-1] == (
        "onnx",
        {"model_path": fp32_file, "precision": "fp32", "threads": 2},
    )

    # 3. Both INT8 and FP32 exist -> prefers onnx-int8
    int8_file = tmp_path / DEFAULT_ONNX_INT8_FILENAME
    int8_file.write_bytes(b"stub-int8")
    pred_int8 = SentimentPredictor(
        backend="auto",
        model_dir=tmp_path,
        tokenizer=synthetic_tokenizer,
    )
    assert pred_int8.backend_name == "onnx-int8"
    assert created[-1][1]["model_path"] == int8_file

    # 4. Explicit onnx_model_path takes top priority
    custom_fp32 = tmp_path / "custom_fp32_model.onnx"
    custom_fp32.write_bytes(b"stub-custom")
    pred_custom = SentimentPredictor(
        backend="auto",
        model_dir=tmp_path,
        onnx_model_path=custom_fp32,
        tokenizer=synthetic_tokenizer,
    )
    assert pred_custom.backend_name == "onnx-fp32"
    assert created[-1][1]["model_path"] == custom_fp32


def test_predictor_loads_local_tokenizer_without_hf(
    synthetic_sp_artifacts: SyntheticSpArtifacts,
    fake_backend_factory: Callable[..., FakeInferenceBackend],
) -> None:
    predictor = SentimentPredictor(
        model_dir=synthetic_sp_artifacts.model_dir,
        inference_backend=fake_backend_factory(scores=[0.88]),
    )
    res = predictor.predict("오늘 기분이 좋다")
    assert res["label"] == "positive"
    assert res["raw_score"] == 0.88


def test_onnx_runtime_backend_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ONNX model file not found"):
        OnnxRuntimeBackend(tmp_path / "missing.onnx")


def test_onnx_runtime_backend_session_config_and_predict_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"fake-onnx")

    captured_init: dict[str, Any] = {}
    captured_feeds: list[dict[str, np.ndarray]] = []

    class _MockInferenceSession:
        def __init__(
            self,
            model_path: str,
            sess_options: ort.SessionOptions,
            providers: list[str],
        ) -> None:
            captured_init["model_path"] = model_path
            captured_init["sess_options"] = sess_options
            captured_init["providers"] = providers

        def get_providers(self) -> list[str]:
            return captured_init["providers"]

        def run(
            self,
            output_names: Any,
            input_feed: dict[str, np.ndarray],
        ) -> list[np.ndarray]:
            assert output_names is None
            captured_feeds.append(input_feed)
            batch_size = input_feed["input_ids"].shape[0]
            # Simulate (B, 1) float64 output to verify flattening and float32 cast
            return [np.linspace(0.1, 0.9, batch_size, dtype=np.float64).reshape(batch_size, 1)]

    monkeypatch.setattr(ort, "InferenceSession", _MockInferenceSession)

    backend = OnnxRuntimeBackend(
        model_path=dummy_model,
        precision="int8",
        intra_op_num_threads=3,
        inter_op_num_threads=1,
    )
    assert isinstance(backend, InferenceBackend)
    assert backend.backend_name == "onnx-int8"
    assert captured_init["model_path"] == str(dummy_model)
    assert (
        captured_init["sess_options"].graph_optimization_level
        == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    assert captured_init["sess_options"].intra_op_num_threads == 3
    assert captured_init["sess_options"].inter_op_num_threads == 1
    assert captured_init["providers"] == ["CPUExecutionProvider"]

    # Pass int32 non-contiguous arrays to verify casting to contiguous int64
    ids = np.asfortranarray(np.array([[2, 5, 3, 1], [2, 6, 3, 1]], dtype=np.int32))
    mask = np.ones((2, 4), dtype=np.int32)
    seg = np.zeros((2, 4), dtype=np.int32)

    scores = backend.predict_scores(ids, mask, seg)

    assert len(captured_feeds) == 1
    feed = captured_feeds[0]
    assert set(feed.keys()) == {"input_ids", "attention_mask", "token_type_ids"}
    for arr in feed.values():
        assert arr.dtype == np.int64
        assert arr.flags["C_CONTIGUOUS"]
        assert arr.shape == (2, 4)

    assert scores.dtype == np.float32
    assert scores.shape == (2,)
    np.testing.assert_allclose(scores, np.array([0.1, 0.9], dtype=np.float32), atol=1e-6)


def test_onnx_runtime_backend_real_synthetic_graph(tmp_path: Path) -> None:
    """Build a tiny 3-input ONNX graph and run real ONNX Runtime dynamic batch inference."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    # Graph: sum(Cast(input_ids + attention_mask + token_type_ids, float), axis=1) -> Sigmoid -> (B, 1)
    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"])
    attention_mask = helper.make_tensor_value_info(
        "attention_mask", TensorProto.INT64, ["batch", "seq"]
    )
    token_type_ids = helper.make_tensor_value_info(
        "token_type_ids", TensorProto.INT64, ["batch", "seq"]
    )
    probability = helper.make_tensor_value_info("probability", TensorProto.FLOAT, ["batch", 1])

    axes_init = helper.make_tensor("axes", TensorProto.INT64, [1], [1])
    scale_init = helper.make_tensor("scale", TensorProto.FLOAT, [1], [0.01])

    nodes = [
        helper.make_node("Add", ["input_ids", "attention_mask"], ["sum_a"]),
        helper.make_node("Add", ["sum_a", "token_type_ids"], ["sum_b"]),
        helper.make_node("Cast", ["sum_b"], ["sum_f"], to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", ["sum_f", "axes"], ["reduced"], keepdims=1),
        helper.make_node("Mul", ["reduced", "scale"], ["scaled"]),
        helper.make_node("Sigmoid", ["scaled"], ["probability"]),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_kobert_graph",
        [input_ids, attention_mask, token_type_ids],
        [probability],
        initializer=[axes_init, scale_init],
    )
    model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model_proto)

    onnx_path = tmp_path / "synthetic_kobert.onnx"
    onnx.save(model_proto, str(onnx_path))

    backend = OnnxRuntimeBackend(onnx_path, precision="fp32", intra_op_num_threads=1)
    assert backend.backend_name == "onnx-fp32"

    single_ids = np.array([[2, 5, 3, 1]], dtype=np.int64)
    single_mask = np.ones((1, 4), dtype=np.int64)
    single_seg = np.zeros((1, 4), dtype=np.int64)
    single_out = backend.predict_scores(single_ids, single_mask, single_seg)
    assert single_out.shape == (1,)
    assert single_out.dtype == np.float32
    assert 0.0 < float(single_out[0]) < 1.0

    batch_ids = np.array([[2, 5, 3, 1], [0, 0, 0, 0], [10, 20, 30, 40]], dtype=np.int64)
    batch_mask = np.ones((3, 4), dtype=np.int64)
    batch_seg = np.zeros((3, 4), dtype=np.int64)
    batch_out = backend.predict_scores(batch_ids, batch_mask, batch_seg)
    assert batch_out.shape == (3,)
    np.testing.assert_allclose(batch_out[0], single_out[0], atol=1e-6)
    assert batch_out[2] > batch_out[0] > batch_out[1]


@pytest.mark.parametrize(
    ("h5_key", "expected_pt_key", "expected_transpose"),
    [
        ("dense/dense/kernel:0", "classifier.weight", True),
        ("dense/dense/bias:0", "classifier.bias", False),
        (
            "tf_bert_model/tf_bert_model/bert/embeddings/word_embeddings/weight:0",
            "bert.embeddings.word_embeddings.weight",
            False,
        ),
        (
            "tf_bert_model/tf_bert_model/bert/embeddings/position_embeddings/embeddings:0",
            "bert.embeddings.position_embeddings.weight",
            False,
        ),
        (
            "tf_bert_model/tf_bert_model/bert/embeddings/LayerNorm/gamma:0",
            "bert.embeddings.LayerNorm.weight",
            False,
        ),
        (
            "tf_bert_model/tf_bert_model/bert/embeddings/LayerNorm/beta:0",
            "bert.embeddings.LayerNorm.bias",
            False,
        ),
        (
            "tf_bert_model/tf_bert_model/bert/encoder/layer_._0/attention/self/query/kernel:0",
            "bert.encoder.layer.0.attention.self.query.weight",
            True,
        ),
        (
            "tf_bert_model/tf_bert_model/bert/pooler/dense/bias:0",
            "bert.pooler.dense.bias",
            False,
        ),
    ],
)
def test_map_keras_h5_key_mapping(
    h5_key: str,
    expected_pt_key: str,
    expected_transpose: bool,
) -> None:
    pt_key, transpose = _map_keras_h5_key(h5_key)
    assert pt_key == expected_pt_key
    assert transpose is expected_transpose


def test_map_keras_h5_key_invalid_paths() -> None:
    with pytest.raises(ValueError, match="Unexpected Keras HDF5 tensor path"):
        _map_keras_h5_key("other_prefix/weights:0")
    with pytest.raises(ValueError, match="Unrecognized parameter leaf"):
        _map_keras_h5_key("tf_bert_model/tf_bert_model/bert/embeddings/unknown_leaf:0")


def test_load_keras_h5_into_torch_synthetic(tmp_path: Path) -> None:
    """Optional-dep test verifying strict Keras HDF5 -> PyTorch weight loading."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    h5py = pytest.importorskip("h5py")

    from backends import _get_kobert_sentiment_net_cls, load_keras_h5_into_torch

    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        type_vocab_size=2,
    )
    net_cls = _get_kobert_sentiment_net_cls()
    source_model = net_cls(config)
    source_model.eval()

    # Serialize source_model weights using exact Keras HDF5 layout
    h5_path = tmp_path / "synthetic_keras.h5"
    with h5py.File(h5_path, "w") as h5f:
        for pt_key, tensor in source_model.state_dict().items():
            arr = tensor.detach().cpu().numpy().astype(np.float32)
            if pt_key == "classifier.weight":
                h5f.create_dataset("dense/dense/kernel:0", data=arr.T)
            elif pt_key == "classifier.bias":
                h5f.create_dataset("dense/dense/bias:0", data=arr)
            else:
                rel = pt_key.removeprefix("bert.")
                parts = rel.split(".")
                # Convert encoder.layer.0 -> encoder/layer_._0
                keras_parts: list[str] = []
                idx = 0
                while idx < len(parts):
                    if parts[idx] == "layer" and idx + 1 < len(parts) and parts[idx + 1].isdigit():
                        keras_parts.append(f"layer_._{parts[idx + 1]}")
                        idx += 2
                    else:
                        keras_parts.append(parts[idx])
                        idx += 1

                leaf = keras_parts[-1]
                parent = keras_parts[-2]
                if parent == "LayerNorm":
                    keras_parts[-1] = "gamma" if leaf == "weight" else "beta"
                elif parent in ("position_embeddings", "token_type_embeddings"):
                    keras_parts[-1] = "embeddings"
                elif parent == "word_embeddings":
                    keras_parts[-1] = "weight"
                elif leaf == "weight":
                    keras_parts[-1] = "kernel"
                    arr = arr.T

                h5_key = "tf_bert_model/tf_bert_model/bert/" + "/".join(keras_parts) + ":0"
                h5f.create_dataset(h5_key, data=arr)

    target_model = net_cls(config)
    target_model.eval()
    loaded_count = load_keras_h5_into_torch(target_model, h5_path)
    assert loaded_count == len(source_model.state_dict())

    ids = torch.tensor([[2, 10, 11, 3, 1, 1]], dtype=torch.long)
    mask = torch.ones_like(ids)
    seg = torch.zeros_like(ids)
    with torch.inference_mode():
        expected = source_model(ids, mask, seg)
        actual = target_model(ids, mask, seg)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    # Missing dataset should fail loudly with tensor count mismatch
    bad_h5 = tmp_path / "incomplete.h5"
    with h5py.File(bad_h5, "w") as h5f:
        h5f.create_dataset("dense/dense/bias:0", data=np.zeros((1,), dtype=np.float32))
    with pytest.raises(ValueError, match="HDF5 tensor count mismatch"):
        load_keras_h5_into_torch(target_model, bad_h5)
