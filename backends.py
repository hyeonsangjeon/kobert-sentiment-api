"""Inference backends for KoBERT Sentiment Analysis (ONNX Runtime & PyTorch H5).

``torch``, ``transformers``, and ``h5py`` are imported lazily so this module and
``OnnxRuntimeBackend`` work in pure ONNX Runtime environments without training
frameworks installed.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

_TF_BERT_PREFIX = "tf_bert_model/tf_bert_model/bert/"
_LAYER_RE = re.compile(r"layer_\._(\d+)")
_KOBERT_SENTIMENT_NET_CLS: type | None = None


@runtime_checkable
class InferenceBackend(Protocol):
    """Protocol implemented by all KoBERT sentiment inference backends."""

    @property
    def backend_name(self) -> str: ...

    def predict_scores(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        token_type_ids: np.ndarray,
    ) -> np.ndarray: ...


class OnnxRuntimeBackend:
    """CPU/EP inference backend powered by ONNX Runtime (INT8 or FP32)."""

    def __init__(
        self,
        model_path: str | Path,
        precision: str = "int8",
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {self.model_path}")

        self.precision = precision
        self._backend_name = f"onnx-{precision}"

        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads is not None:
            sess_options.intra_op_num_threads = intra_op_num_threads
        if inter_op_num_threads is not None:
            sess_options.inter_op_num_threads = inter_op_num_threads

        selected_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=selected_providers,
        )
        logger.info(
            "Loaded OnnxRuntimeBackend (%s) from %s using providers=%s",
            self._backend_name,
            self.model_path,
            self.session.get_providers(),
        )

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def predict_scores(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        token_type_ids: np.ndarray,
    ) -> np.ndarray:
        feeds = {
            "input_ids": np.ascontiguousarray(input_ids, dtype=np.int64),
            "attention_mask": np.ascontiguousarray(attention_mask, dtype=np.int64),
            "token_type_ids": np.ascontiguousarray(token_type_ids, dtype=np.int64),
        }
        outputs = self.session.run(None, feeds)
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1)


def _map_keras_h5_key(h5_name: str) -> tuple[str, bool]:
    """Map a Keras HDF5 dataset path from ``fsi_comment_sentiment_model.h5`` to PyTorch."""
    if h5_name == "dense/dense/kernel:0":
        return "classifier.weight", True
    if h5_name == "dense/dense/bias:0":
        return "classifier.bias", False

    if not h5_name.startswith(_TF_BERT_PREFIX):
        raise ValueError(f"Unexpected Keras HDF5 tensor path: {h5_name!r}")

    rel = h5_name[len(_TF_BERT_PREFIX) :]
    if rel.endswith(":0"):
        rel = rel[:-2]
    rel = _LAYER_RE.sub(r"layer.\1", rel)
    parts = rel.split("/")
    leaf = parts[-1]

    transpose = False
    if leaf == "kernel":
        parts[-1] = "weight"
        transpose = True
    elif leaf == "gamma":
        parts[-1] = "weight"
    elif leaf == "beta":
        parts[-1] = "bias"
    elif leaf == "embeddings":
        parts[-1] = "weight"
    elif leaf in ("weight", "bias"):
        pass
    else:
        raise ValueError(f"Unrecognized parameter leaf {leaf!r} in HDF5 path {h5_name!r}")

    return "bert." + ".".join(parts), transpose


def _get_kobert_sentiment_net_cls() -> type:
    """Lazily define and cache ``KoBertSentimentNet`` without importing torch at module import."""
    global _KOBERT_SENTIMENT_NET_CLS
    if _KOBERT_SENTIMENT_NET_CLS is None:
        try:
            import torch
            import torch.nn as nn
            from transformers import BertConfig, BertModel
        except ImportError as exc:
            raise ImportError(
                "PyTorch backend requires optional 'torch' dependencies "
                "(torch, transformers, h5py). Install with: uv sync --extra torch"
            ) from exc

        class KoBertSentimentNet(nn.Module):
            """PyTorch equivalent of the fine-tuned Keras ``TFBertModel + Dense(1, sigmoid)``."""

            def __init__(self, config: BertConfig) -> None:
                super().__init__()
                self.bert = BertModel(config)
                self.classifier = nn.Linear(config.hidden_size, 1)

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor,
            ) -> torch.Tensor:
                outputs = self.bert(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
                return torch.sigmoid(self.classifier(outputs.pooler_output))

        _KOBERT_SENTIMENT_NET_CLS = KoBertSentimentNet
    return _KOBERT_SENTIMENT_NET_CLS


def load_keras_h5_into_torch(model: Any, h5_path: str | Path) -> int:
    """Load all Keras HDF5 datasets into ``KoBertSentimentNet`` with ``strict=True``.

    Returns the exact number of tensors loaded (201 for KoBERT-base + binary head).
    """
    try:
        import h5py
        import torch
    except ImportError as exc:
        raise ImportError(
            "Loading Keras .h5 weights requires 'h5py' and 'torch'. "
            "Install with: uv sync --extra torch"
        ) from exc

    path = Path(h5_path)
    if not path.is_file():
        raise FileNotFoundError(f"Keras HDF5 weights file not found: {path}")

    state_dict: dict[str, torch.Tensor] = {}
    dataset_count = 0

    def _visit(name: str, obj: Any) -> None:
        nonlocal dataset_count
        if not isinstance(obj, h5py.Dataset):
            return
        dataset_count += 1
        pt_key, transpose = _map_keras_h5_key(name)
        if pt_key in state_dict:
            raise ValueError(f"Duplicate PyTorch key {pt_key!r} mapped from HDF5 dataset {name!r}")
        arr = np.asarray(obj[()], dtype=np.float32)
        if transpose:
            arr = np.ascontiguousarray(arr.T)
        state_dict[pt_key] = torch.from_numpy(arr)

    with h5py.File(path, "r") as h5_file:
        h5_file.visititems(_visit)

    expected_count = len(model.state_dict())
    if dataset_count != len(state_dict) or dataset_count != expected_count:
        raise ValueError(
            f"HDF5 tensor count mismatch: read {dataset_count} datasets "
            f"(mapped {len(state_dict)}), but PyTorch model expects {expected_count} parameters."
        )

    model.load_state_dict(state_dict, strict=True)
    logger.info(
        "Loaded all %d tensors from %s into PyTorch model (strict=True)", dataset_count, path
    )
    return dataset_count


def create_pytorch_sentiment_model(
    config_path_or_repo: str | Path,
    h5_path: str | Path,
) -> Any:
    """Instantiate ``KoBertSentimentNet`` from config and load all weights from ``h5_path``."""
    try:
        from transformers import BertConfig
    except ImportError as exc:
        raise ImportError(
            "Creating PyTorch KoBERT model requires 'transformers'. "
            "Install with: uv sync --extra torch"
        ) from exc

    cfg_target = Path(config_path_or_repo)
    if cfg_target.is_file():
        config = BertConfig.from_json_file(str(cfg_target))
    elif cfg_target.is_dir() and (cfg_target / "config.json").is_file():
        config = BertConfig.from_json_file(str(cfg_target / "config.json"))
    else:
        config = BertConfig.from_pretrained(str(config_path_or_repo))

    net_cls = _get_kobert_sentiment_net_cls()
    model = net_cls(config)
    load_keras_h5_into_torch(model, h5_path)
    model.eval()
    return model


class PyTorchBackend:
    """FP32 inference backend loading ``fsi_comment_sentiment_model.h5`` directly into PyTorch."""

    def __init__(
        self,
        model_repo: str = "HyeonSang/kobert-sentiment",
        config_path: str | Path | None = None,
        h5_path: str | Path | None = None,
        device: str = "cpu",
        model_dir: str | Path | None = None,
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorchBackend requires optional 'torch' dependencies "
                "(torch, transformers, h5py). Install with: uv sync --extra torch, "
                "or export an ONNX model with: python scripts/export_onnx.py"
            ) from exc

        self.model_repo = model_repo
        self.device = torch.device(device)

        resolved_config = self._resolve_file(
            explicit_path=config_path,
            filename="config.json",
            model_dir=model_dir,
        )
        resolved_h5 = self._resolve_file(
            explicit_path=h5_path,
            filename="fsi_comment_sentiment_model.h5",
            model_dir=model_dir,
            extra_local_paths=[
                Path(__file__).resolve().parent / "data" / "fsi_comment_sentiment_model.h5"
            ],
        )

        self.model = create_pytorch_sentiment_model(resolved_config, resolved_h5)
        self.model.to(self.device)
        self.model.eval()
        logger.info("Loaded PyTorchBackend (pytorch-fp32) on device=%s", self.device)

    def _resolve_file(
        self,
        explicit_path: str | Path | None,
        filename: str,
        model_dir: str | Path | None = None,
        extra_local_paths: Sequence[Path] = (),
    ) -> Path:
        if explicit_path is not None:
            path = Path(explicit_path)
            if not path.is_file():
                raise FileNotFoundError(f"Required model artifact not found: {path}")
            return path

        candidates: list[Path] = []
        if model_dir is not None:
            candidates.append(Path(model_dir) / filename)
        candidates.extend(extra_local_paths)
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        try:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(repo_id=self.model_repo, filename=filename))
        except Exception as exc:
            raise FileNotFoundError(
                f"Could not locate {filename!r} locally or download from Hugging Face repo "
                f"{self.model_repo!r}. Ensure network access or place {filename!r} in "
                f"{model_dir or 'models'}."
            ) from exc

    @property
    def backend_name(self) -> str:
        return "pytorch-fp32"

    def predict_scores(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        token_type_ids: np.ndarray,
    ) -> np.ndarray:
        import torch

        ids_t = torch.as_tensor(
            np.ascontiguousarray(input_ids, dtype=np.int64),
            dtype=torch.long,
            device=self.device,
        )
        mask_t = torch.as_tensor(
            np.ascontiguousarray(attention_mask, dtype=np.int64),
            dtype=torch.long,
            device=self.device,
        )
        seg_t = torch.as_tensor(
            np.ascontiguousarray(token_type_ids, dtype=np.int64),
            dtype=torch.long,
            device=self.device,
        )
        with torch.inference_mode():
            probs = self.model(ids_t, mask_t, seg_t)
        return probs.detach().cpu().numpy().astype(np.float32).reshape(-1)
