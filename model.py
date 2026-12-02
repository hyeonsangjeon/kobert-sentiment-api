"""KoBERT Sentiment model orchestration for single and batched inference."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from backends import InferenceBackend, OnnxRuntimeBackend, PyTorchBackend
from tokenizer import DEFAULT_MASK_MODE, VOCAB_FILES_NAMES, KoBertTokenizer

logger = logging.getLogger(__name__)

VALID_BACKENDS = ("auto", "onnx-int8", "onnx-fp32", "pytorch")
DEFAULT_ONNX_INT8_FILENAME = "kobert_sentiment_int8.onnx"
DEFAULT_ONNX_FP32_FILENAME = "kobert_sentiment_fp32.onnx"


class SentimentPredictor:
    """Encapsulates standalone KoBertTokenizer and pluggable ONNX/PyTorch backends."""

    def __init__(
        self,
        model_repo: str = "HyeonSang/kobert-sentiment",
        seq_len: int = 32,
        backend: str = "auto",
        model_dir: str | Path = "models",
        onnx_model_path: str | Path | None = None,
        intra_op_num_threads: int | None = None,
        mask_mode: str = DEFAULT_MASK_MODE,
        tokenizer: KoBertTokenizer | None = None,
        inference_backend: InferenceBackend | None = None,
    ) -> None:
        if mask_mode not in ("legacy", "pad"):
            raise ValueError(f"Unsupported mask_mode {mask_mode!r}; expected 'legacy' or 'pad'")

        self.model_repo = model_repo
        self.seq_len = seq_len
        self.model_dir = Path(model_dir)
        self.onnx_model_path = Path(onnx_model_path) if onnx_model_path is not None else None
        self.intra_op_num_threads = intra_op_num_threads
        self.mask_mode = mask_mode

        self.tokenizer = tokenizer if tokenizer is not None else self._load_tokenizer()
        self.backend: InferenceBackend = (
            inference_backend if inference_backend is not None else self._resolve_backend(backend)
        )
        logger.info(
            "SentimentPredictor ready (backend=%s, seq_len=%d, mask_mode=%s)",
            self.backend_name,
            self.seq_len,
            self.mask_mode,
        )

    @property
    def backend_name(self) -> str:
        """Identifier of the active inference backend (e.g. ``onnx-int8``)."""
        return self.backend.backend_name

    def _load_tokenizer(self) -> KoBertTokenizer:
        local_vocab_file = self.model_dir / VOCAB_FILES_NAMES["vocab_file"]
        local_vocab_txt = self.model_dir / VOCAB_FILES_NAMES["vocab_txt"]

        if local_vocab_file.is_file() and local_vocab_txt.is_file():
            logger.info("Loading tokenizer from local directory: %s", self.model_dir)
            return KoBertTokenizer(vocab_file=local_vocab_file, vocab_txt=local_vocab_txt)

        from huggingface_hub import hf_hub_download

        vocab_file = hf_hub_download(
            repo_id=self.model_repo, filename=VOCAB_FILES_NAMES["vocab_file"]
        )
        vocab_txt = hf_hub_download(
            repo_id=self.model_repo, filename=VOCAB_FILES_NAMES["vocab_txt"]
        )
        return KoBertTokenizer(vocab_file=vocab_file, vocab_txt=vocab_txt)

    def _resolve_backend(self, backend: str) -> InferenceBackend:
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}")

        int8_path = self.model_dir / DEFAULT_ONNX_INT8_FILENAME
        fp32_path = self.model_dir / DEFAULT_ONNX_FP32_FILENAME

        if backend == "onnx-int8":
            target = self.onnx_model_path if self.onnx_model_path is not None else int8_path
            if not target.is_file():
                raise FileNotFoundError(
                    f"ONNX INT8 model not found at '{target}'. "
                    f"Run `python scripts/export_onnx.py --precision int8 --output-dir {self.model_dir}` "
                    "to generate it."
                )
            return OnnxRuntimeBackend(
                model_path=target,
                precision="int8",
                intra_op_num_threads=self.intra_op_num_threads,
            )

        if backend == "onnx-fp32":
            target = self.onnx_model_path if self.onnx_model_path is not None else fp32_path
            if not target.is_file():
                raise FileNotFoundError(
                    f"ONNX FP32 model not found at '{target}'. "
                    f"Run `python scripts/export_onnx.py --precision fp32 --output-dir {self.model_dir}` "
                    "to generate it."
                )
            return OnnxRuntimeBackend(
                model_path=target,
                precision="fp32",
                intra_op_num_threads=self.intra_op_num_threads,
            )

        if backend == "pytorch":
            return PyTorchBackend(model_repo=self.model_repo, model_dir=self.model_dir)

        # backend == "auto"
        if self.onnx_model_path is not None and self.onnx_model_path.is_file():
            precision = "fp32" if "fp32" in self.onnx_model_path.name.lower() else "int8"
            return OnnxRuntimeBackend(
                model_path=self.onnx_model_path,
                precision=precision,
                intra_op_num_threads=self.intra_op_num_threads,
            )

        if int8_path.is_file():
            return OnnxRuntimeBackend(
                model_path=int8_path,
                precision="int8",
                intra_op_num_threads=self.intra_op_num_threads,
            )

        if fp32_path.is_file():
            return OnnxRuntimeBackend(
                model_path=fp32_path,
                precision="fp32",
                intra_op_num_threads=self.intra_op_num_threads,
            )

        logger.info(
            "No ONNX model found in '%s' (%s / %s); falling back to PyTorchBackend. "
            "Run `python scripts/export_onnx.py` for faster ONNX Runtime CPU inference.",
            self.model_dir,
            DEFAULT_ONNX_INT8_FILENAME,
            DEFAULT_ONNX_FP32_FILENAME,
        )
        return PyTorchBackend(model_repo=self.model_repo, model_dir=self.model_dir)

    def predict(self, text: str) -> dict[str, Any]:
        """Run sentiment prediction on a single Korean sentence."""
        t0 = time.perf_counter()
        input_ids, attention_mask, token_type_ids = self.tokenizer.encode_batch(
            [text], max_length=self.seq_len, mask_mode=self.mask_mode
        )
        scores = self.backend.predict_scores(input_ids, attention_mask, token_type_ids)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        score = float(np.ravel(scores)[0])
        is_positive = score >= 0.5
        return {
            "text": text,
            "sentiment": "긍정" if is_positive else "부정",
            "label": "positive" if is_positive else "negative",
            "confidence": round((score if is_positive else 1.0 - score) * 100.0, 2),
            "raw_score": round(score, 4),
            "latency_ms": round(latency_ms, 3),
            "backend": self.backend_name,
        }

    def predict_batch(self, texts: Sequence[str]) -> dict[str, Any]:
        """Run vectorized tokenization and a single batched inference pass."""
        texts_list = list(texts)
        if not texts_list:
            raise ValueError("texts must not be empty")

        t0 = time.perf_counter()
        input_ids, attention_mask, token_type_ids = self.tokenizer.encode_batch(
            texts_list, max_length=self.seq_len, mask_mode=self.mask_mode
        )
        scores = self.backend.predict_scores(input_ids, attention_mask, token_type_ids)
        total_ms = (time.perf_counter() - t0) * 1000.0

        flat_scores = np.ravel(scores)
        results: list[dict[str, Any]] = []
        for text, raw_val in zip(texts_list, flat_scores, strict=True):
            score = float(raw_val)
            is_pos = score >= 0.5
            results.append(
                {
                    "text": text,
                    "sentiment": "긍정" if is_pos else "부정",
                    "label": "positive" if is_pos else "negative",
                    "confidence": round((score if is_pos else 1.0 - score) * 100.0, 2),
                    "raw_score": round(score, 4),
                }
            )

        return {
            "results": results,
            "count": len(texts_list),
            "backend": self.backend_name,
            "total_latency_ms": round(total_ms, 3),
            "avg_latency_ms": round(total_ms / len(texts_list), 3),
        }
