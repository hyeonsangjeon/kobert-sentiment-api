#!/usr/bin/env python3
"""Export fine-tuned KoBERT Keras HDF5 weights to self-contained ONNX FP32 / INT8.

Examples
--------
    python scripts/export_onnx.py --precision both --output-dir models --verify
    python scripts/export_onnx.py --precision int8 --output-dir models --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backends import OnnxRuntimeBackend, PyTorchBackend  # noqa: E402
from model import DEFAULT_ONNX_FP32_FILENAME, DEFAULT_ONNX_INT8_FILENAME  # noqa: E402
from tokenizer import DEFAULT_MASK_MODE, VOCAB_FILES_NAMES, KoBertTokenizer  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("export_onnx")

# 4 UI example sentences (from static/index.html) + 4 additional clear Korean sentiment examples.
VERIFICATION_SAMPLES: list[tuple[str, str]] = [
    ("positive", "오늘 날씨가 정말 좋아서 기분이 좋습니다"),
    ("negative", "서비스가 너무 느려서 화가 납니다"),
    ("positive", "이 영화 진짜 재미있다"),
    ("negative", "배송이 너무 늦어서 실망입니다"),
    ("positive", "친절하고 빠른 응대에 정말 만족합니다"),
    ("negative", "최악의 경험이었고 다시는 이용하고 싶지 않아요"),
    ("positive", "앱이 깔끔하고 편리해서 매일 잘 쓰고 있습니다"),
    ("negative", "오류가 자꾸 발생하고 고객센터 연결도 안 됩니다"),
]

RUNTIME_ASSET_FILENAMES = (
    "config.json",
    VOCAB_FILES_NAMES["vocab_file"],
    VOCAB_FILES_NAMES["vocab_txt"],
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_single_file_onnx(onnx_path: Path) -> None:
    """Guarantee the exported ONNX graph is a single self-contained file (no .onnx.data)."""
    import onnx

    data_sidecar = onnx_path.parent / f"{onnx_path.name}.data"
    extra_sidecars = list(onnx_path.parent.glob(f"{onnx_path.stem}*.data"))
    if data_sidecar.exists() or extra_sidecars:
        logger.info("Consolidating external ONNX weights into single file: %s", onnx_path)
        model_proto = onnx.load(str(onnx_path), load_external_data=True)
        onnx.save_model(model_proto, str(onnx_path), save_as_external_data=False)
        for sidecar in {data_sidecar, *extra_sidecars}:
            if sidecar.exists():
                sidecar.unlink()

    onnx.checker.check_model(str(onnx_path))


def download_and_stage_assets(model_repo: str, output_dir: Path) -> dict[str, Path]:
    """Download/cache required HuggingFace files and copy runtime assets to output_dir."""
    from huggingface_hub import hf_hub_download

    output_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}

    for filename in RUNTIME_ASSET_FILENAMES:
        src = Path(hf_hub_download(repo_id=model_repo, filename=filename))
        dst = output_dir / filename
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        staged[filename] = dst

    h5_src = Path(hf_hub_download(repo_id=model_repo, filename="fsi_comment_sentiment_model.h5"))
    staged["fsi_comment_sentiment_model.h5"] = h5_src
    return staged


def export_fp32_onnx(
    pytorch_model: Any,
    fp32_path: Path,
    seq_len: int,
    opset: int,
) -> None:
    """Export PyTorch KoBertSentimentNet to ONNX FP32 with dynamic batch & sequence axes."""
    import torch

    dummy_ids = torch.full((1, seq_len), 1, dtype=torch.long)
    dummy_ids[0, 0] = 2  # [CLS]
    dummy_ids[0, 1] = 3  # [SEP]
    dummy_mask = torch.ones((1, seq_len), dtype=torch.long)
    dummy_seg = torch.zeros((1, seq_len), dtype=torch.long)

    logger.info("Exporting ONNX FP32 (opset=%d) -> %s", opset, fp32_path)
    with torch.inference_mode():
        torch.onnx.export(
            pytorch_model,
            (dummy_ids, dummy_mask, dummy_seg),
            str(fp32_path),
            dynamo=False,
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["probability"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "token_type_ids": {0: "batch_size", 1: "seq_len"},
                "probability": {0: "batch_size"},
            },
        )

    ensure_single_file_onnx(fp32_path)
    logger.info("Exported FP32 ONNX: %.2f MB", fp32_path.stat().st_size / (1024 * 1024))


def quantize_int8_onnx(fp32_path: Path, int8_path: Path) -> None:
    """Apply shape-inference pre-processing and dynamic INT8 quantization (MatMul + Gemm)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    preprocessed_path = int8_path.parent / f".{int8_path.stem}_preprocessed.onnx"
    try:
        logger.info("Running ONNX Runtime quant_pre_process...")
        quant_pre_process(
            input_model_path=str(fp32_path),
            output_model_path=str(preprocessed_path),
            skip_symbolic_shape=True,
            save_as_external_data=False,
        )
        quant_source = preprocessed_path
    except Exception as exc:
        logger.warning(
            "quant_pre_process failed (%s); falling back to direct quantize_dynamic", exc
        )
        quant_source = fp32_path

    try:
        logger.info("Quantizing ONNX to dynamic INT8 -> %s", int8_path)
        quantize_dynamic(
            model_input=str(quant_source),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
    finally:
        if preprocessed_path.exists():
            preprocessed_path.unlink()

    ensure_single_file_onnx(int8_path)
    logger.info("Exported INT8 ONNX: %.2f MB", int8_path.stat().st_size / (1024 * 1024))


def _benchmark_single_ms(
    backend: Any,
    single_inputs: tuple[np.ndarray, np.ndarray, np.ndarray],
    warmup: int = 3,
    runs: int = 10,
) -> float:
    for _ in range(warmup):
        backend.predict_scores(*single_inputs)
    timings: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        backend.predict_scores(*single_inputs)
        timings.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(timings))


def verify_exports(
    tokenizer: KoBertTokenizer,
    pytorch_backend: PyTorchBackend,
    fp32_path: Path | None,
    int8_path: Path | None,
    seq_len: int,
) -> dict[str, Any]:
    """Verify numerical parity, label agreement, dynamic batching, and CPU latency."""
    expected_labels = [label for label, _ in VERIFICATION_SAMPLES]
    texts = [text for _, text in VERIFICATION_SAMPLES]

    batch_inputs = tokenizer.encode_batch(texts, max_length=seq_len, mask_mode=DEFAULT_MASK_MODE)
    single_inputs = tuple(arr[:1] for arr in batch_inputs)

    pt_scores = pytorch_backend.predict_scores(*batch_inputs)
    pt_labels = ["positive" if float(s) >= 0.5 else "negative" for s in pt_scores]
    pt_acc = sum(p == e for p, e in zip(pt_labels, expected_labels, strict=True)) / len(texts)
    pt_ms = _benchmark_single_ms(pytorch_backend, single_inputs)

    summary: dict[str, Any] = {
        "num_samples": len(texts),
        "mask_mode": DEFAULT_MASK_MODE,
        "pytorch_fp32": {
            "reference_accuracy": round(pt_acc, 4),
            "median_single_ms": round(pt_ms, 3),
            "scores": [round(float(s), 6) for s in pt_scores],
        },
    }
    logger.info(
        "PyTorch FP32 | accuracy=%d/%d (%.1f%%) | median_single=%.2f ms",
        int(round(pt_acc * len(texts))),
        len(texts),
        pt_acc * 100.0,
        pt_ms,
    )

    if fp32_path is not None and fp32_path.is_file():
        ort_fp32 = OnnxRuntimeBackend(fp32_path, precision="fp32")
        fp32_scores = ort_fp32.predict_scores(*batch_inputs)
        fp32_single = ort_fp32.predict_scores(*single_inputs)
        fp32_labels = ["positive" if float(s) >= 0.5 else "negative" for s in fp32_scores]

        diffs = np.abs(fp32_scores - pt_scores)
        max_diff = float(np.max(diffs))
        mean_diff = float(np.mean(diffs))
        single_batch_diff = float(abs(fp32_single[0] - fp32_scores[0]))
        agreement = sum(a == b for a, b in zip(fp32_labels, pt_labels, strict=True)) / len(texts)
        acc = sum(p == e for p, e in zip(fp32_labels, expected_labels, strict=True)) / len(texts)
        fp32_ms = _benchmark_single_ms(ort_fp32, single_inputs)

        summary["onnx_fp32"] = {
            "max_abs_diff_vs_pytorch": round(max_diff, 8),
            "mean_abs_diff_vs_pytorch": round(mean_diff, 8),
            "single_vs_batch_diff": round(single_batch_diff, 8),
            "label_agreement_vs_pytorch": round(agreement, 4),
            "reference_accuracy": round(acc, 4),
            "median_single_ms": round(fp32_ms, 3),
            "scores": [round(float(s), 6) for s in fp32_scores],
        }
        logger.info(
            "ONNX FP32    | max_diff=%.2e | agreement=%.1f%% | accuracy=%.1f%% | median_single=%.2f ms",
            max_diff,
            agreement * 100.0,
            acc * 100.0,
            fp32_ms,
        )
        if max_diff >= 1e-4:
            raise AssertionError(
                f"ONNX FP32 parity check failed: max_abs_diff={max_diff:.6e} >= 1e-4"
            )
        if agreement < 1.0:
            raise AssertionError(f"ONNX FP32 label agreement failed: {agreement:.2%} < 100%")

    if int8_path is not None and int8_path.is_file():
        ort_int8 = OnnxRuntimeBackend(int8_path, precision="int8")
        int8_scores = ort_int8.predict_scores(*batch_inputs)
        int8_single = ort_int8.predict_scores(*single_inputs)
        int8_labels = ["positive" if float(s) >= 0.5 else "negative" for s in int8_scores]

        diffs = np.abs(int8_scores - pt_scores)
        max_diff = float(np.max(diffs))
        mean_diff = float(np.mean(diffs))
        single_batch_diff = float(abs(int8_single[0] - int8_scores[0]))
        agreement = sum(a == b for a, b in zip(int8_labels, pt_labels, strict=True)) / len(texts)
        acc = sum(p == e for p, e in zip(int8_labels, expected_labels, strict=True)) / len(texts)
        int8_ms = _benchmark_single_ms(ort_int8, single_inputs)

        summary["onnx_int8"] = {
            "max_abs_diff_vs_pytorch": round(max_diff, 8),
            "mean_abs_diff_vs_pytorch": round(mean_diff, 8),
            "single_vs_batch_diff": round(single_batch_diff, 8),
            "label_agreement_vs_pytorch": round(agreement, 4),
            "reference_accuracy": round(acc, 4),
            "median_single_ms": round(int8_ms, 3),
            "scores": [round(float(s), 6) for s in int8_scores],
        }
        logger.info(
            "ONNX INT8    | max_diff=%.4f | mean_diff=%.4f | agreement=%.1f%% | accuracy=%.1f%% | median_single=%.2f ms",
            max_diff,
            mean_diff,
            agreement * 100.0,
            acc * 100.0,
            int8_ms,
        )
        if agreement < 1.0:
            raise AssertionError(
                f"ONNX INT8 label agreement on reference set fell below 100%: {agreement:.2%}"
            )

    return summary


def write_manifest(
    output_dir: Path,
    model_repo: str,
    precision: str,
    seq_len: int,
    opset: int,
    verification: dict[str, Any] | None,
) -> Path:
    """Write ``manifest.json`` with exported file sizes, SHA256 digests, and verification stats."""
    tracked_names = [
        *RUNTIME_ASSET_FILENAMES,
        DEFAULT_ONNX_FP32_FILENAME,
        DEFAULT_ONNX_INT8_FILENAME,
    ]
    files_meta: dict[str, dict[str, Any]] = {}
    for name in tracked_names:
        file_path = output_dir / name
        if file_path.is_file():
            size_bytes = file_path.stat().st_size
            files_meta[name] = {
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "sha256": sha256_file(file_path),
            }

    manifest = {
        "model_repo": model_repo,
        "precision": precision,
        "opset": opset,
        "seq_len": seq_len,
        "mask_mode": DEFAULT_MASK_MODE,
        "exported_at": datetime.now(UTC).isoformat(),
        "files": files_meta,
        "verification": verification,
    }

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    logger.info("Wrote manifest -> %s", manifest_path)
    return manifest_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export KoBERT sentiment model from Keras HDF5 to ONNX FP32 / INT8."
    )
    parser.add_argument(
        "--model-repo",
        default="HyeonSang/kobert-sentiment",
        help="Hugging Face repository ID containing config.json, tokenizer files, and .h5 weights.",
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory where ONNX models, tokenizer assets, and manifest.json will be written.",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "int8", "both"),
        default="both",
        help="Target ONNX precision(s) to keep in output-dir.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=32,
        help="Default sequence length used for dummy export trace and verification.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version.",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run PyTorch vs ONNX numerical parity and sentiment accuracy verification.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)

    staged = download_and_stage_assets(args.model_repo, output_dir)
    pytorch_backend = PyTorchBackend(
        model_repo=args.model_repo,
        config_path=staged["config.json"],
        h5_path=staged["fsi_comment_sentiment_model.h5"],
        device="cpu",
    )

    fp32_path = output_dir / DEFAULT_ONNX_FP32_FILENAME
    int8_path = output_dir / DEFAULT_ONNX_INT8_FILENAME

    export_fp32_onnx(
        pytorch_model=pytorch_backend.model,
        fp32_path=fp32_path,
        seq_len=args.seq_len,
        opset=args.opset,
    )

    if args.precision in ("int8", "both"):
        quantize_int8_onnx(fp32_path=fp32_path, int8_path=int8_path)
    elif int8_path.exists():
        int8_path.unlink()

    verification: dict[str, Any] | None = None
    if args.verify:
        tokenizer = KoBertTokenizer(
            vocab_file=staged[VOCAB_FILES_NAMES["vocab_file"]],
            vocab_txt=staged[VOCAB_FILES_NAMES["vocab_txt"]],
        )
        verification = verify_exports(
            tokenizer=tokenizer,
            pytorch_backend=pytorch_backend,
            fp32_path=fp32_path,
            int8_path=int8_path if args.precision in ("int8", "both") else None,
            seq_len=args.seq_len,
        )

    if args.precision == "int8" and fp32_path.exists():
        logger.info("Removing intermediate FP32 ONNX artifact (--precision int8): %s", fp32_path)
        fp32_path.unlink()

    write_manifest(
        output_dir=output_dir,
        model_repo=args.model_repo,
        precision=args.precision,
        seq_len=args.seq_len,
        opset=args.opset,
        verification=verification,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
