"""Deterministic offline unit tests for standalone ``KoBertTokenizer``."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import SyntheticSpArtifacts
from tokenizer import SPIECE_UNDERLINE, VOCAB_FILES_NAMES, KoBertTokenizer


def test_vocab_size_and_special_token_ids(synthetic_tokenizer: KoBertTokenizer) -> None:
    tok = synthetic_tokenizer
    assert tok.vocab_size == len(tok.get_vocab())
    assert tok.vocab_size > 20
    assert tok.unk_token_id == 0
    assert tok.pad_token_id == 1
    assert tok.cls_token_id == 2
    assert tok.sep_token_id == 3
    assert tok.mask_token_id == 4
    assert tok.all_special_tokens == ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
    assert tok.all_special_ids == [0, 1, 2, 3, 4]


def test_tokenize_korean_and_special_tokens_preserved(
    synthetic_tokenizer: KoBertTokenizer,
) -> None:
    tok = synthetic_tokenizer
    tokens = tok.tokenize("오늘 기분이 좋다")
    assert len(tokens) >= 2
    assert tok.convert_tokens_to_string(tokens) == "오늘 기분이 좋다"

    mixed = tok.tokenize("[CLS] 오늘 [MASK] 좋다 [SEP]")
    assert mixed[0] == "[CLS]"
    assert "[MASK]" in mixed
    assert mixed[-1] == "[SEP]"

    assert tok.tokenize("") == []


def test_preprocess_text_nfkd_accents_quotes_whitespace_and_case(
    synthetic_sp_artifacts: SyntheticSpArtifacts,
) -> None:
    default_tok = KoBertTokenizer(
        vocab_file=synthetic_sp_artifacts.vocab_file,
        vocab_txt=synthetic_sp_artifacts.vocab_txt,
    )
    assert default_tok.preprocess_text("  ``café''\t\nHello  ") == '"cafe" Hello'

    keep_accents_tok = KoBertTokenizer(
        vocab_file=synthetic_sp_artifacts.vocab_file,
        vocab_txt=synthetic_sp_artifacts.vocab_txt,
        keep_accents=True,
        remove_space=False,
        do_lower_case=True,
    )
    assert keep_accents_tok.preprocess_text("  café  Hello ") == "  café  hello "


def test_comma_after_digit_splitting(
    synthetic_tokenizer: KoBertTokenizer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = synthetic_tokenizer

    # 1. Real SentencePiece model emits user-defined symbol "100," (without leading SPIECE_UNDERLINE)
    #    and KoBertTokenizer splits the trailing comma off the digits.
    raw_sp_pieces = tok.sp_model.EncodeAsPieces("100,")
    assert any(p.endswith(",") and len(p) > 1 and p[-2].isdigit() for p in raw_sp_pieces)

    tokens = tok.tokenize("100,")
    assert tokens[-1] == ","
    assert not any(len(t) > 1 and t.endswith(",") and t[-2].isdigit() for t in tokens)
    assert tok.convert_tokens_to_string(tokens) == "100,"

    # 2. Explicitly exercise both branches of the comma-after-digit splitter:
    #    - piece starting with SPIECE_UNDERLINE ("▁12,")
    #    - piece NOT starting with SPIECE_UNDERLINE ("34,")
    original_encode = tok.sp_model.EncodeAsPieces

    class _StubSpModel:
        def EncodeAsPieces(self, text: str) -> list[str]:
            if text == "STUB_BOTH":
                return [f"{SPIECE_UNDERLINE}12,", "34,", f"{SPIECE_UNDERLINE}원"]
            return original_encode(text)

    monkeypatch.setattr(tok, "sp_model", _StubSpModel())
    split_tokens = tok.tokenize("STUB_BOTH")
    assert split_tokens.count(",") == 2
    assert split_tokens[-1] == f"{SPIECE_UNDERLINE}원"
    assert not any(len(t) > 1 and t.endswith(",") and t[-2].isdigit() for t in split_tokens)


def test_encode_special_tokens_padding_and_truncation(
    synthetic_tokenizer: KoBertTokenizer,
) -> None:
    tok = synthetic_tokenizer
    text = "오늘 날씨가 정말 좋아서 기분이 좋습니다"

    ids_no_special = tok.encode(text, add_special_tokens=False)
    ids_with_special = tok.encode(text, add_special_tokens=True)
    assert ids_with_special == [tok.cls_token_id, *ids_no_special, tok.sep_token_id]

    # Truncation with special tokens preserves [CLS] ... [SEP] within max_length
    truncated = tok.encode(text, max_length=6, truncation=True, add_special_tokens=True)
    assert len(truncated) == 6
    assert truncated[0] == tok.cls_token_id
    assert truncated[-1] == tok.sep_token_id

    # Truncation without special tokens
    truncated_plain = tok.encode(text, max_length=4, truncation=True, add_special_tokens=False)
    assert len(truncated_plain) == 4
    assert truncated_plain == ids_no_special[:4]

    # Edge case: max_length=1 with special tokens truncates cleanly to length 1
    assert tok.encode(text, max_length=1, truncation=True, add_special_tokens=True) == [
        tok.cls_token_id
    ]

    # Padding to max_length
    padded = tok.encode(
        "오늘",
        max_length=10,
        padding="max_length",
        truncation=True,
        add_special_tokens=True,
    )
    assert len(padded) == 10
    assert padded[0] == tok.cls_token_id
    assert padded[-1] == tok.pad_token_id
    assert tok.sep_token_id in padded

    # padding=True with max_length behaves identically for short inputs
    padded_bool = tok.encode("오늘", max_length=10, padding=True, add_special_tokens=True)
    assert padded_bool == padded

    with pytest.raises(ValueError, match="max_length must be set"):
        tok.encode("오늘", padding="max_length")


def test_encode_batch_legacy_vs_pad_mask_mode(synthetic_tokenizer: KoBertTokenizer) -> None:
    tok = synthetic_tokenizer
    seq_len = 12
    # First sentence uses in-vocab Korean tokens (no [UNK]); second contains OOV characters -> [UNK] (ID 0).
    texts = ["오늘 기분이 좋다", "오늘 🚀✨ 좋다"]

    ids_leg, mask_leg, seg_leg = tok.encode_batch(texts, max_length=seq_len, mask_mode="legacy")
    ids_pad, mask_pad, seg_pad = tok.encode_batch(texts, max_length=seq_len, mask_mode="pad")

    for arr in (ids_leg, mask_leg, seg_leg, ids_pad, mask_pad, seg_pad):
        assert arr.shape == (2, seq_len)
        assert arr.dtype == np.int64
        assert arr.flags["C_CONTIGUOUS"]

    np.testing.assert_array_equal(ids_leg, ids_pad)
    np.testing.assert_array_equal(seg_leg, np.zeros((2, seq_len), dtype=np.int64))
    np.testing.assert_array_equal(seg_pad, np.zeros((2, seq_len), dtype=np.int64))

    # Row 0 has no [UNK] (ID 0) and DOES have trailing [PAD] (ID 1):
    # - legacy mode attends over every position (all 1s)
    # - pad mode masks [PAD] tokens with 0
    assert int(np.sum(ids_leg[0] == 0)) == 0
    assert int(np.sum(ids_leg[0] == tok.pad_token_id)) > 0
    np.testing.assert_array_equal(mask_leg[0], np.ones(seq_len, dtype=np.int64))
    np.testing.assert_array_equal(mask_pad[0], (ids_pad[0] != tok.pad_token_id).astype(np.int64))
    assert int(mask_pad[0].sum()) < seq_len

    # Row 1 has at least one [UNK] (ID 0):
    # - legacy mode sets exactly (seq_len - count(ID==0)) leading 1s and count(ID==0) trailing 0s
    # - pad mode marks non-[PAD] tokens (including [UNK]) as 1 and [PAD] as 0
    unk_count = int(np.sum(ids_leg[1] == 0))
    assert unk_count >= 1
    expected_legacy_row1 = np.array(
        [1] * (seq_len - unk_count) + [0] * unk_count,
        dtype=np.int64,
    )
    np.testing.assert_array_equal(mask_leg[1], expected_legacy_row1)
    np.testing.assert_array_equal(mask_pad[1], (ids_pad[1] != tok.pad_token_id).astype(np.int64))


def test_encode_batch_empty_and_invalid_mask_mode(synthetic_tokenizer: KoBertTokenizer) -> None:
    tok = synthetic_tokenizer
    ids, mask, seg = tok.encode_batch([], max_length=8, mask_mode="legacy")
    assert ids.shape == (0, 8)
    assert mask.shape == (0, 8)
    assert seg.shape == (0, 8)
    assert ids.dtype == mask.dtype == seg.dtype == np.int64

    with pytest.raises(ValueError, match="Unsupported mask_mode"):
        tok.encode_batch(["오늘"], max_length=8, mask_mode="unknown")


def test_convert_tokens_ids_and_sequence_helpers(synthetic_tokenizer: KoBertTokenizer) -> None:
    tok = synthetic_tokenizer
    tokens = tok.tokenize("배송이 너무 늦어서 실망입니다")
    ids = tok.convert_tokens_to_ids(tokens)
    assert isinstance(ids, list)
    assert tok.convert_ids_to_tokens(ids) == tokens
    assert tok.convert_tokens_to_ids("[CLS]") == tok.cls_token_id
    assert tok.convert_tokens_to_ids("__NON_EXISTENT_TOKEN__") == tok.unk_token_id
    assert tok.convert_ids_to_tokens(tok.sep_token_id) == "[SEP]"
    assert tok.convert_tokens_to_string(tokens) == "배송이 너무 늦어서 실망입니다"

    pair_ids = tok.build_inputs_with_special_tokens([5, 6], [7])
    assert pair_ids == [tok.cls_token_id, 5, 6, tok.sep_token_id, 7, tok.sep_token_id]
    assert tok.get_special_tokens_mask([5, 6], [7]) == [1, 0, 0, 1, 0, 1]
    assert tok.get_special_tokens_mask(pair_ids, already_has_special_tokens=True) == [
        1,
        0,
        0,
        1,
        0,
        1,
    ]
    assert tok.create_token_type_ids_from_sequences([5, 6]) == [0, 0, 0, 0]
    assert tok.create_token_type_ids_from_sequences([5, 6], [7]) == [0, 0, 0, 0, 1, 1]

    with pytest.raises(ValueError, match="should not supply a second sequence"):
        tok.get_special_tokens_mask(pair_ids, [7], already_has_special_tokens=True)


def test_save_vocabulary_roundtrip_and_invalid_dir(
    synthetic_tokenizer: KoBertTokenizer,
    tmp_path: Path,
) -> None:
    tok = synthetic_tokenizer

    out_dir = tmp_path / "saved_vocab"
    out_dir.mkdir()
    saved = tok.save_vocabulary(out_dir)
    assert saved is not None
    saved_model, saved_txt = saved
    assert Path(saved_model) == out_dir / VOCAB_FILES_NAMES["vocab_file"]
    assert Path(saved_txt) == out_dir / VOCAB_FILES_NAMES["vocab_txt"]
    assert Path(saved_model).is_file()
    assert Path(saved_txt).is_file()

    reloaded = KoBertTokenizer(vocab_file=saved_model, vocab_txt=saved_txt)
    sample = "친절하고 빠른 응대에 정말 만족합니다"
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.tokenize(sample) == tok.tokenize(sample)
    assert reloaded.encode(sample, max_length=16, padding="max_length", truncation=True) == (
        tok.encode(sample, max_length=16, padding="max_length", truncation=True)
    )

    prefixed = tok.save_vocabulary(out_dir, filename_prefix="custom")
    assert prefixed is not None
    assert Path(prefixed[0]).name == f"custom-{VOCAB_FILES_NAMES['vocab_file']}"
    assert Path(prefixed[1]).name == f"custom-{VOCAB_FILES_NAMES['vocab_txt']}"

    missing_dir = tmp_path / "does_not_exist"
    assert tok.save_vocabulary(missing_dir) is None


def test_pickle_roundtrip(synthetic_tokenizer: KoBertTokenizer) -> None:
    tok = synthetic_tokenizer
    restored: KoBertTokenizer = pickle.loads(pickle.dumps(tok))

    sample = "이 영화 진짜 재미있다"
    assert restored.vocab_size == tok.vocab_size
    assert restored.tokenize(sample) == tok.tokenize(sample)

    orig_batch = tok.encode_batch([sample, "오늘 기분이 좋다"], max_length=12)
    restored_batch = restored.encode_batch([sample, "오늘 기분이 좋다"], max_length=12)
    for orig_arr, restored_arr in zip(orig_batch, restored_batch, strict=True):
        np.testing.assert_array_equal(orig_arr, restored_arr)
