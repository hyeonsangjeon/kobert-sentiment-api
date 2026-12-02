"""Shared deterministic offline fixtures for KoBERT tests.

All fixtures operate strictly offline with synthetic SentencePiece artifacts and
mocked inference backends so CI passes without Hugging Face downloads, local
``models/`` artifacts, or optional ``torch`` dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sentencepiece as spm

from model import SentimentPredictor
from tokenizer import VOCAB_FILES_NAMES, KoBertTokenizer

_SYNTHETIC_CORPUS_LINES: tuple[str, ...] = (
    "오늘 날씨가 정말 좋아서 기분이 좋습니다",
    "서비스가 너무 느려서 화가 납니다",
    "이 영화 진짜 재미있다",
    "배송이 너무 늦어서 실망입니다",
    "친절하고 빠른 응대에 정말 만족합니다",
    "최악의 경험이었고 다시는 이용하고 싶지 않아요",
    "앱이 깔끔하고 편리해서 매일 잘 쓰고 있습니다",
    "오류가 자꾸 발생하고 고객센터 연결도 안 됩니다",
    "오늘 기분이 좋다",
    "가격은 100, 200, 1,000원입니다",
    "수량 12,34 확인 완료",
    "cafe Hello World Test 200,",
)


@dataclass(frozen=True)
class SyntheticSpArtifacts:
    """Paths to a tiny deterministic SentencePiece model and matching vocab.txt."""

    model_dir: Path
    vocab_file: Path
    vocab_txt: Path


class FakeInferenceBackend:
    """Deterministic, inspectable mock implementing ``backends.InferenceBackend``."""

    def __init__(
        self,
        scores: Sequence[float] | None = None,
        score_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
        default_score: float = 0.9,
        backend_name: str = "onnx-int8",
    ) -> None:
        self._scores = list(scores) if scores is not None else None
        self._score_fn = score_fn
        self._default_score = float(default_score)
        self._backend_name = backend_name
        self.calls: list[dict[str, Any]] = []

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def predict_scores(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        token_type_ids: np.ndarray,
    ) -> np.ndarray:
        self.calls.append(
            {
                "input_ids": np.array(input_ids, copy=True),
                "attention_mask": np.array(attention_mask, copy=True),
                "token_type_ids": np.array(token_type_ids, copy=True),
                "batch_size": int(input_ids.shape[0]),
                "seq_len": int(input_ids.shape[1]),
                "dtypes": (input_ids.dtype, attention_mask.dtype, token_type_ids.dtype),
            }
        )

        if self._score_fn is not None:
            return np.asarray(
                self._score_fn(input_ids, attention_mask, token_type_ids),
                dtype=np.float32,
            ).reshape(-1)

        batch_size = int(input_ids.shape[0])
        if self._scores is not None:
            if len(self._scores) < batch_size:
                raise ValueError(
                    f"FakeInferenceBackend configured with {len(self._scores)} score(s), "
                    f"but received batch of size {batch_size}."
                )
            return np.asarray(self._scores[:batch_size], dtype=np.float32)

        return np.full((batch_size,), self._default_score, dtype=np.float32)


@pytest.fixture(scope="session")
def synthetic_sp_artifacts(tmp_path_factory: pytest.TempPathFactory) -> SyntheticSpArtifacts:
    """Train a tiny deterministic Korean SentencePiece model once per test session."""
    model_dir = tmp_path_factory.mktemp("synthetic_kobert_sp")
    corpus_path = model_dir / "corpus.txt"
    # Repeat corpus lines so unigram merges (including "▁200,") are stable.
    corpus_lines = list(_SYNTHETIC_CORPUS_LINES) * 15
    corpus_path.write_text("\n".join(corpus_lines) + "\n", encoding="utf-8")

    model_prefix = model_dir / "sp_synthetic"
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        model_type="unigram",
        vocab_size=120,
        character_coverage=1.0,
        user_defined_symbols=["100,"],
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=-1,
        minloglevel=2,
    )

    vocab_file = model_dir / VOCAB_FILES_NAMES["vocab_file"]
    (model_dir / "sp_synthetic.model").replace(vocab_file)

    sp = spm.SentencePieceProcessor(model_file=str(vocab_file))
    # Preserve KoBERT special token ID layout: [UNK]=0, [PAD]=1, [CLS]=2, [SEP]=3, [MASK]=4.
    special_tokens = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
    seen = set(special_tokens)
    vocab_tokens = list(special_tokens)
    for idx in range(sp.get_piece_size()):
        piece = sp.id_to_piece(idx)
        if piece in ("<unk>", "<s>", "</s>"):
            continue
        if piece not in seen:
            seen.add(piece)
            vocab_tokens.append(piece)

    vocab_txt = model_dir / VOCAB_FILES_NAMES["vocab_txt"]
    vocab_txt.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")

    return SyntheticSpArtifacts(
        model_dir=model_dir,
        vocab_file=vocab_file,
        vocab_txt=vocab_txt,
    )


@pytest.fixture
def synthetic_tokenizer(synthetic_sp_artifacts: SyntheticSpArtifacts) -> KoBertTokenizer:
    """Return a fresh KoBertTokenizer backed by synthetic offline SentencePiece files."""
    return KoBertTokenizer(
        vocab_file=synthetic_sp_artifacts.vocab_file,
        vocab_txt=synthetic_sp_artifacts.vocab_txt,
    )


@pytest.fixture
def fake_backend_factory() -> Callable[..., FakeInferenceBackend]:
    """Factory creating configurable ``FakeInferenceBackend`` instances."""

    def _factory(
        scores: Sequence[float] | None = None,
        score_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
        default_score: float = 0.9,
        backend_name: str = "onnx-int8",
    ) -> FakeInferenceBackend:
        return FakeInferenceBackend(
            scores=scores,
            score_fn=score_fn,
            default_score=default_score,
            backend_name=backend_name,
        )

    return _factory


@pytest.fixture
def make_predictor(
    synthetic_tokenizer: KoBertTokenizer,
) -> Callable[..., tuple[SentimentPredictor, FakeInferenceBackend]]:
    """Factory creating a ``SentimentPredictor`` paired with an inspectable fake backend."""

    def _make(
        scores: Sequence[float] | None = None,
        default_score: float = 0.92,
        seq_len: int = 16,
        backend_name: str = "onnx-int8",
        mask_mode: str = "legacy",
    ) -> tuple[SentimentPredictor, FakeInferenceBackend]:
        backend = FakeInferenceBackend(
            scores=scores,
            default_score=default_score,
            backend_name=backend_name,
        )
        predictor = SentimentPredictor(
            seq_len=seq_len,
            mask_mode=mask_mode,
            tokenizer=synthetic_tokenizer,
            inference_backend=backend,
        )
        return predictor, backend

    return _make
