"""Standalone KoBertTokenizer — SentencePiece-based tokenizer for KoBERT.

Intentionally has zero dependency on ``transformers`` or ``torch`` so that the
lightweight ONNX Runtime container can run without ML training frameworks.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from collections.abc import Sequence
from shutil import copyfile

import numpy as np

logger = logging.getLogger(__name__)

VOCAB_FILES_NAMES = {
    "vocab_file": "tokenizer_78b3253a26.model",
    "vocab_txt": "vocab.txt",
}

PRETRAINED_VOCAB_FILES_MAP = {
    "vocab_file": {
        "HyeonSang/kobert-sentiment": "https://huggingface.co/HyeonSang/kobert-sentiment/resolve/main/tokenizer_78b3253a26.model",
    },
    "vocab_txt": {
        "HyeonSang/kobert-sentiment": "https://huggingface.co/HyeonSang/kobert-sentiment/resolve/main/vocab.txt",
    },
}

PRETRAINED_POSITIONAL_EMBEDDINGS_SIZES = {
    "HyeonSang/kobert-sentiment": 512,
}

PRETRAINED_INIT_CONFIGURATION = {
    "HyeonSang/kobert-sentiment": {"do_lower_case": False},
}

SPIECE_UNDERLINE = "\u2581"

# Empirically verified against the fine-tuned ``fsi_comment_sentiment_model.h5`` weights:
# The original fine-tuning pipeline built the attention mask by counting ID ``0``
# (``[UNK]``) rather than ``pad_token_id == 1`` (``[PAD]``), meaning the fine-tuned model
# attended over ``[PAD]`` positions during training. On 12 clear Korean sentiment
# sentences (including the 4 UI examples), ``mask_mode="legacy"`` achieves 12/12 accuracy
# with crisp probabilities (>=0.96 positive, <=0.0087 negative), whereas ``mask_mode="pad"``
# misclassifies "서비스가 너무 느려서 화가 납니다" (0.5228 positive vs 0.0087 negative).
DEFAULT_MASK_MODE = "legacy"


class KoBertTokenizer:
    """Standalone SentencePiece-based tokenizer for KoBERT.

    Requires ``sentencepiece`` and ``numpy`` (no ``transformers`` dependency).
    """

    vocab_files_names = VOCAB_FILES_NAMES
    pretrained_vocab_files_map = PRETRAINED_VOCAB_FILES_MAP
    pretrained_init_configuration = PRETRAINED_INIT_CONFIGURATION
    max_model_input_sizes = PRETRAINED_POSITIONAL_EMBEDDINGS_SIZES

    def __init__(
        self,
        vocab_file: str | os.PathLike[str],
        vocab_txt: str | os.PathLike[str],
        do_lower_case: bool = False,
        remove_space: bool = True,
        keep_accents: bool = False,
        unk_token: str = "[UNK]",
        sep_token: str = "[SEP]",
        pad_token: str = "[PAD]",
        cls_token: str = "[CLS]",
        mask_token: str = "[MASK]",
        **kwargs,
    ) -> None:
        self.vocab_file = os.fspath(vocab_file)
        self.vocab_txt = os.fspath(vocab_txt)
        self.do_lower_case = do_lower_case
        self.remove_space = remove_space
        self.keep_accents = keep_accents

        self.unk_token = unk_token
        self.sep_token = sep_token
        self.pad_token = pad_token
        self.cls_token = cls_token
        self.mask_token = mask_token

        self.token2idx: dict[str, int] = {}
        self.idx2token: list[str] = []
        with open(self.vocab_txt, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                token = line.strip()
                self.token2idx[token] = idx
                self.idx2token.append(token)

        self._special_tokens: list[str] = list(
            dict.fromkeys([unk_token, pad_token, cls_token, sep_token, mask_token])
        )
        self._special_tokens_set: set[str] = set(self._special_tokens)
        self._special_tokens_pattern = re.compile(
            "("
            + "|".join(
                re.escape(tok) for tok in sorted(self._special_tokens, key=len, reverse=True)
            )
            + ")"
        )

        self.sp_model = self._load_sp_model(self.vocab_file)

    @staticmethod
    def _load_sp_model(vocab_file: str):
        try:
            import sentencepiece as spm
        except ImportError:
            logger.warning(
                "You need to install SentencePiece to use KoBertTokenizer: "
                "https://github.com/google/sentencepiece  "
                "pip install sentencepiece"
            )
            raise
        return spm.SentencePieceProcessor(model_file=vocab_file)

    # ------------------------------------------------------------------
    # Special token IDs & Vocabulary
    # ------------------------------------------------------------------

    @property
    def unk_token_id(self) -> int:
        return self.token2idx[self.unk_token]

    @property
    def pad_token_id(self) -> int:
        return self.token2idx[self.pad_token]

    @property
    def cls_token_id(self) -> int:
        return self.token2idx[self.cls_token]

    @property
    def sep_token_id(self) -> int:
        return self.token2idx[self.sep_token]

    @property
    def mask_token_id(self) -> int:
        return self.token2idx[self.mask_token]

    @property
    def all_special_tokens(self) -> list[str]:
        return list(self._special_tokens)

    @property
    def all_special_ids(self) -> list[int]:
        return [self.token2idx[t] for t in self._special_tokens]

    @property
    def vocab_size(self) -> int:
        return len(self.idx2token)

    def get_vocab(self) -> dict[str, int]:
        return self.token2idx.copy()

    # ------------------------------------------------------------------
    # Pickle support
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["sp_model"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__ = state
        self.sp_model = self._load_sp_model(self.vocab_file)

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    def preprocess_text(self, inputs: str) -> str:
        if self.remove_space:
            outputs = " ".join(inputs.strip().split())
        else:
            outputs = inputs
        outputs = outputs.replace("``", '"').replace("''", '"')

        if not self.keep_accents:
            outputs = unicodedata.normalize("NFKD", outputs)
            outputs = "".join(c for c in outputs if not unicodedata.combining(c))
        if self.do_lower_case:
            outputs = outputs.lower()

        return outputs

    def _tokenize(self, text: str, return_unicode: bool = True, sample: bool = False) -> list[str]:
        """Tokenize a plain string (without splitting special tokens)."""
        text = self.preprocess_text(text)
        if not text:
            return []

        if not sample:
            pieces = self.sp_model.EncodeAsPieces(text)
        else:
            pieces = self.sp_model.SampleEncodeAsPieces(text, 64, 0.1)

        new_pieces: list[str] = []
        for piece in pieces:
            if len(piece) > 1 and piece[-1] == "," and piece[-2].isdigit():
                cur_pieces = self.sp_model.EncodeAsPieces(piece[:-1].replace(SPIECE_UNDERLINE, ""))
                if (
                    cur_pieces
                    and piece[0] != SPIECE_UNDERLINE
                    and cur_pieces[0][0] == SPIECE_UNDERLINE
                ):
                    if len(cur_pieces[0]) == 1:
                        cur_pieces = cur_pieces[1:]
                    else:
                        cur_pieces[0] = cur_pieces[0][1:]
                cur_pieces.append(piece[-1])
                new_pieces.extend(cur_pieces)
            else:
                new_pieces.append(piece)

        return new_pieces

    def tokenize(self, text: str, **kwargs) -> list[str]:
        """Tokenize a string, preserving special tokens verbatim."""
        if not text:
            return []

        tokens: list[str] = []
        for segment in self._special_tokens_pattern.split(text):
            if not segment:
                continue
            if segment in self._special_tokens_set:
                tokens.append(segment)
            else:
                tokens.extend(self._tokenize(segment, **kwargs))
        return tokens

    # ------------------------------------------------------------------
    # ID ↔ Token conversion
    # ------------------------------------------------------------------

    def _convert_token_to_id(self, token: str) -> int:
        """Convert a token string to an integer ID using the vocabulary."""
        return self.token2idx.get(token, self.unk_token_id)

    def _convert_id_to_token(self, index: int, return_unicode: bool = True) -> str:
        """Convert an integer ID to its token string using the vocabulary."""
        return self.idx2token[index]

    def convert_tokens_to_ids(self, tokens: str | Sequence[str]) -> int | list[int]:
        """Convert a single token or sequence of tokens into vocabulary IDs."""
        if isinstance(tokens, str):
            return self._convert_token_to_id(tokens)
        return [self._convert_token_to_id(token) for token in tokens]

    def convert_ids_to_tokens(self, ids: int | Sequence[int]) -> str | list[str]:
        """Convert a single ID or sequence of IDs into token strings."""
        if isinstance(ids, int):
            return self._convert_id_to_token(ids)
        return [self._convert_id_to_token(index) for index in ids]

    def convert_tokens_to_string(self, tokens: Sequence[str]) -> str:
        """Convert a sequence of sub-word tokens into a single string."""
        return "".join(tokens).replace(SPIECE_UNDERLINE, " ").strip()

    # ------------------------------------------------------------------
    # Special tokens & Encoding
    # ------------------------------------------------------------------

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        """Build model inputs: ``[CLS] X [SEP]`` or ``[CLS] A [SEP] B [SEP]``."""
        if token_ids_1 is None:
            return [self.cls_token_id] + token_ids_0 + [self.sep_token_id]
        cls = [self.cls_token_id]
        sep = [self.sep_token_id]
        return cls + token_ids_0 + sep + token_ids_1 + sep

    def get_special_tokens_mask(
        self,
        token_ids_0: Sequence[int],
        token_ids_1: Sequence[int] | None = None,
        already_has_special_tokens: bool = False,
    ) -> list[int]:
        if already_has_special_tokens:
            if token_ids_1 is not None:
                raise ValueError(
                    "You should not supply a second sequence if the provided sequence of "
                    "ids is already formatted with special tokens for the model."
                )
            return [1 if x in (self.sep_token_id, self.cls_token_id) else 0 for x in token_ids_0]

        if token_ids_1 is not None:
            return [1] + ([0] * len(token_ids_0)) + [1] + ([0] * len(token_ids_1)) + [1]
        return [1] + ([0] * len(token_ids_0)) + [1]

    def create_token_type_ids_from_sequences(
        self, token_ids_0: Sequence[int], token_ids_1: Sequence[int] | None = None
    ) -> list[int]:
        if token_ids_1 is None:
            return [0] * (len(token_ids_0) + 2)
        return [0] * (len(token_ids_0) + 2) + [1] * (len(token_ids_1) + 1)

    def encode(
        self,
        text: str,
        max_length: int | None = None,
        padding: str | bool = False,
        truncation: bool = False,
        add_special_tokens: bool = True,
    ) -> list[int]:
        """Encode text into token IDs matching HuggingFace ``PreTrainedTokenizer.encode``."""
        tokens = self.tokenize(text)
        ids = [self._convert_token_to_id(token) for token in tokens]

        if truncation and max_length is not None:
            if add_special_tokens:
                ids = ids[: max(0, max_length - 2)]
            else:
                ids = ids[:max_length]

        if add_special_tokens:
            ids = self.build_inputs_with_special_tokens(ids)
            if truncation and max_length is not None and len(ids) > max_length:
                ids = ids[:max_length]

        if padding == "max_length":
            if max_length is None:
                raise ValueError("max_length must be set when padding='max_length'")
            if len(ids) < max_length:
                ids = ids + [self.pad_token_id] * (max_length - len(ids))
        elif padding is True and max_length is not None and len(ids) < max_length:
            ids = ids + [self.pad_token_id] * (max_length - len(ids))

        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        max_length: int = 32,
        mask_mode: str = DEFAULT_MASK_MODE,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Tokenize a batch of texts into ``(input_ids, attention_mask, token_type_ids)``.

        Returns three contiguous ``np.int64`` arrays of shape ``(len(texts), max_length)``.

        Parameters
        ----------
        texts:
            Input strings to encode.
        max_length:
            Fixed sequence length (padded/truncated).
        mask_mode:
            - ``"legacy"`` (default): matches the fine-tuning mask of
              ``fsi_comment_sentiment_model.h5`` (``num_zeros = ids.count(0)``).
            - ``"pad"``: standard ``1`` for non-``pad_token_id`` tokens, ``0`` for ``[PAD]``.
        """
        if mask_mode not in ("legacy", "pad"):
            raise ValueError(f"Unsupported mask_mode {mask_mode!r}; expected 'legacy' or 'pad'")

        batch_size = len(texts)
        input_ids = np.full((batch_size, max_length), self.pad_token_id, dtype=np.int64)
        token_type_ids = np.zeros((batch_size, max_length), dtype=np.int64)

        if batch_size == 0:
            attention_mask = np.zeros((0, max_length), dtype=np.int64)
            return input_ids, attention_mask, token_type_ids

        for i, text in enumerate(texts):
            ids = self.encode(
                text,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                add_special_tokens=True,
            )
            input_ids[i] = ids

        if mask_mode == "legacy":
            attention_mask = np.zeros((batch_size, max_length), dtype=np.int64)
            zero_counts = np.sum(input_ids == 0, axis=1)
            for i, num_zeros in enumerate(zero_counts):
                ones_len = max_length - int(num_zeros)
                if ones_len > 0:
                    attention_mask[i, :ones_len] = 1
        else:
            attention_mask = (input_ids != self.pad_token_id).astype(np.int64)

        return (
            np.ascontiguousarray(input_ids, dtype=np.int64),
            np.ascontiguousarray(attention_mask, dtype=np.int64),
            np.ascontiguousarray(token_type_ids, dtype=np.int64),
        )

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save_vocabulary(
        self, save_directory: str | os.PathLike[str], filename_prefix: str | None = None
    ) -> tuple[str, str] | None:
        """Save the SentencePiece vocabulary model and ``vocab.txt`` to a directory."""
        save_dir = os.fspath(save_directory)
        if not os.path.isdir(save_dir):
            logger.error("Vocabulary path (%s) should be a directory", save_dir)
            return None

        prefix = f"{filename_prefix}-" if filename_prefix else ""
        out_vocab_model = os.path.join(save_dir, prefix + VOCAB_FILES_NAMES["vocab_file"])
        if os.path.abspath(self.vocab_file) != os.path.abspath(out_vocab_model):
            copyfile(self.vocab_file, out_vocab_model)

        index = 0
        out_vocab_txt = os.path.join(save_dir, prefix + VOCAB_FILES_NAMES["vocab_txt"])
        with open(out_vocab_txt, "w", encoding="utf-8") as writer:
            for token, token_index in sorted(self.token2idx.items(), key=lambda kv: kv[1]):
                if index != token_index:
                    logger.warning(
                        "Saving vocabulary to %s: vocabulary indices are not consecutive. "
                        "Please check that the vocabulary is not corrupted!",
                        out_vocab_txt,
                    )
                    index = token_index
                writer.write(token + "\n")
                index += 1

        return out_vocab_model, out_vocab_txt
