#!/usr/bin/env python3
"""Reproducible latency, throughput, parity, and API cost benchmark for KoBERT Sentiment.

Measures real local CPU performance across PyTorch FP32, ONNX Runtime FP32, and
ONNX Runtime INT8 backends on a 16-sentence labeled Korean evaluation corpus,
and computes a strictly separated deterministic cost reference from published
LLM API token list prices.

Examples
--------
    uv run python benchmarks/bench_latency.py --warmup 20 --runs 80 --output-json benchmarks/results.json --markdown
    uv run python benchmarks/bench_latency.py --backends onnx-fp32 onnx-int8 --batch-sizes 1 8 32 --markdown
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import (  # noqa: E402
    DEFAULT_ONNX_FP32_FILENAME,
    DEFAULT_ONNX_INT8_FILENAME,
    SentimentPredictor,
)
from tokenizer import DEFAULT_MASK_MODE, VOCAB_FILES_NAMES, KoBertTokenizer  # noqa: E402

VALID_BACKEND_CHOICES = ("pytorch", "onnx-fp32", "onnx-int8")
H5_FILENAME = "fsi_comment_sentiment_model.h5"


@dataclass(frozen=True)
class EvaluationSample:
    """Single labeled Korean sentence in the benchmark corpus."""

    sample_id: int
    expected_label: str
    category: str
    text: str


# 16 diverse, balanced (8 positive / 8 negative) Korean evaluation sentences:
# includes all 4 UI examples from static/index.html plus customer service,
# mobile app, FSI/finance service, and product/delivery reviews.
EVALUATION_CORPUS: tuple[EvaluationSample, ...] = (
    EvaluationSample(1, "positive", "ui_example", "오늘 날씨가 정말 좋아서 기분이 좋습니다"),
    EvaluationSample(2, "negative", "ui_example", "서비스가 너무 느려서 화가 납니다"),
    EvaluationSample(3, "positive", "ui_example", "이 영화 진짜 재미있다"),
    EvaluationSample(4, "negative", "ui_example", "배송이 너무 늦어서 실망입니다"),
    EvaluationSample(5, "positive", "customer_service", "친절하고 빠른 응대에 정말 만족합니다"),
    EvaluationSample(
        6, "negative", "customer_service", "최악의 경험이었고 다시는 이용하고 싶지 않아요"
    ),
    EvaluationSample(7, "positive", "app_review", "앱이 깔끔하고 편리해서 매일 잘 쓰고 있습니다"),
    EvaluationSample(8, "negative", "app_review", "오류가 자꾸 발생하고 고객센터 연결도 안 됩니다"),
    EvaluationSample(
        9, "positive", "fsi_finance", "비대면 계좌 개설이 빠르고 간편해서 아주 좋았습니다"
    ),
    EvaluationSample(
        10, "negative", "fsi_finance", "이체 오류가 반복되고 상담 연결도 너무 오래 걸립니다"
    ),
    EvaluationSample(
        11, "positive", "fsi_finance", "카드 혜택 안내가 명확하고 앱 사용성이 훌륭합니다"
    ),
    EvaluationSample(12, "negative", "fsi_finance", "수수료 안내가 불친절해서 이용하기 불편합니다"),
    EvaluationSample(
        13, "positive", "product_delivery", "포장이 꼼꼼하고 제품 품질도 기대 이상으로 좋습니다"
    ),
    EvaluationSample(
        14, "negative", "product_delivery", "상품이 파손되어 왔는데 교환 처리가 너무 늦습니다"
    ),
    EvaluationSample(
        15, "positive", "product_delivery", "가격 대비 성능이 뛰어나서 주변에도 추천하고 싶습니다"
    ),
    EvaluationSample(
        16, "negative", "product_delivery", "설명과 다른 불량품이 도착해서 정말 실망스럽습니다"
    ),
)


@dataclass(frozen=True)
class PublishedApiModelPrice:
    """Verified published list price for a cloud LLM API model."""

    model: str
    vendor: str
    input_usd_per_1m_tokens: float
    output_usd_per_1m_tokens: float
    source_url: str


PUBLISHED_LLM_PRICING_AS_OF = "2026-12"
LLM_API_COST_DISCLAIMER = (
    "Cost estimates below are deterministic arithmetic projections from published vendor "
    "list prices (NOT live LLM API latency benchmarks). Live cloud LLM API requests also "
    "incur network RTT and time-to-first-token (TTFT) overhead."
)
LLM_INPUT_TOKENS_PER_CLASSIFICATION = 80
LLM_OUTPUT_TOKENS_PER_CLASSIFICATION = 15
LLM_VOLUME_EXAMPLES: tuple[int, ...] = (100_000, 1_000_000)

PUBLISHED_LLM_API_PRICES: tuple[PublishedApiModelPrice, ...] = (
    PublishedApiModelPrice(
        model="Gemini 2.5 Flash-Lite",
        vendor="Google",
        input_usd_per_1m_tokens=0.10,
        output_usd_per_1m_tokens=0.40,
        source_url="https://ai.google.dev/gemini-api/docs/pricing",
    ),
    PublishedApiModelPrice(
        model="GPT-4o mini",
        vendor="OpenAI",
        input_usd_per_1m_tokens=0.15,
        output_usd_per_1m_tokens=0.60,
        source_url="https://developers.openai.com/api/docs/pricing",
    ),
    PublishedApiModelPrice(
        model="GPT-4.1 mini",
        vendor="OpenAI",
        input_usd_per_1m_tokens=0.40,
        output_usd_per_1m_tokens=1.60,
        source_url="https://developers.openai.com/api/docs/pricing",
    ),
    PublishedApiModelPrice(
        model="Gemini 2.5 Flash",
        vendor="Google",
        input_usd_per_1m_tokens=0.30,
        output_usd_per_1m_tokens=2.50,
        source_url="https://ai.google.dev/gemini-api/docs/pricing",
    ),
    PublishedApiModelPrice(
        model="Claude Haiku 4.5",
        vendor="Anthropic",
        input_usd_per_1m_tokens=1.00,
        output_usd_per_1m_tokens=5.00,
        source_url="https://platform.claude.com/docs/en/about-claude/pricing",
    ),
)


def _sanitize_path(path: Path, model_repo: str | None = None) -> str:
    """Convert any local filesystem path to a repo-relative or logical path without PII."""
    try:
        resolved = path.resolve()
        repo_resolved = REPO_ROOT.resolve()
        return resolved.relative_to(repo_resolved).as_posix()
    except ValueError:
        if model_repo is not None and path.name == H5_FILENAME:
            return f"hf://{model_repo}/{path.name}"
        return path.name


def _sanitize_command(argv: Sequence[str]) -> str:
    """Build a privacy-safe reproducible CLI command string."""
    path_flags = {"--model-dir", "--output-json"}
    sanitized: list[str] = ["uv", "run", "python", "benchmarks/bench_latency.py"]

    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token in path_flags and idx + 1 < len(argv):
            sanitized.append(token)
            sanitized.append(_sanitize_path(Path(argv[idx + 1])))
            idx += 2
            continue

        matched_prefix = next((flag for flag in path_flags if token.startswith(f"{flag}=")), None)
        if matched_prefix is not None:
            raw_val = token.split("=", 1)[1]
            sanitized.append(f"{matched_prefix}={_sanitize_path(Path(raw_val))}")
            idx += 1
            continue

        sanitized.append(token)
        idx += 1

    return shlex.join(sanitized)


def _detect_cpu_brand() -> str:
    """Detect CPU brand string without leaking private hostnames."""
    system = platform.system()
    if system == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=True,
                capture_output=True,
                text=True,
            )
            brand = proc.stdout.strip()
            if brand:
                return brand
        except Exception:
            pass
    elif system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.lower().startswith("model name"):
                        _, _, value = line.partition(":")
                        brand = value.strip()
                        if brand:
                            return brand
            except Exception:
                pass

    return platform.processor().strip() or platform.machine() or "unknown"


def _optional_module_version(module_name: str) -> str | None:
    try:
        mod = __import__(module_name)
    except ImportError:
        return None
    return getattr(mod, "__version__", None)


def _find_cached_h5_path(model_dir: Path, model_repo: str) -> Path | None:
    """Locate local or HuggingFace-cached H5 weights without triggering network I/O."""
    local_candidates = [
        model_dir / H5_FILENAME,
        REPO_ROOT / "data" / H5_FILENAME,
    ]
    for candidate in local_candidates:
        if candidate.is_file():
            return candidate

    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=model_repo, filename=H5_FILENAME)
        if isinstance(cached, str):
            cached_path = Path(cached)
            if cached_path.is_file():
                return cached_path
    except Exception:
        return None
    return None


def collect_model_artifacts(model_dir: Path, model_repo: str) -> dict[str, Any]:
    """Measure model artifact file sizes on disk with sanitized paths."""
    artifacts: dict[str, dict[str, Any]] = {}

    h5_path = _find_cached_h5_path(model_dir, model_repo)
    if h5_path is not None:
        h5_bytes = h5_path.stat().st_size
        artifacts["pytorch_h5"] = {
            "filename": H5_FILENAME,
            "path": _sanitize_path(h5_path, model_repo=model_repo),
            "size_bytes": h5_bytes,
            "size_mib": round(h5_bytes / (1024 * 1024), 2),
        }

    for key, filename in (
        ("onnx_fp32", DEFAULT_ONNX_FP32_FILENAME),
        ("onnx_int8", DEFAULT_ONNX_INT8_FILENAME),
    ):
        path = model_dir / filename
        if path.is_file():
            size_bytes = path.stat().st_size
            artifacts[key] = {
                "filename": filename,
                "path": _sanitize_path(path),
                "size_bytes": size_bytes,
                "size_mib": round(size_bytes / (1024 * 1024), 2),
            }

    comparisons: dict[str, float] = {}
    if "onnx_int8" in artifacts and "onnx_fp32" in artifacts:
        int8_b = artifacts["onnx_int8"]["size_bytes"]
        fp32_b = artifacts["onnx_fp32"]["size_bytes"]
        comparisons["int8_vs_fp32_size_reduction_pct"] = round((1.0 - int8_b / fp32_b) * 100.0, 2)
        comparisons["int8_vs_fp32_compression_ratio"] = round(fp32_b / int8_b, 2)
    if "onnx_int8" in artifacts and "pytorch_h5" in artifacts:
        int8_b = artifacts["onnx_int8"]["size_bytes"]
        h5_b = artifacts["pytorch_h5"]["size_bytes"]
        comparisons["int8_vs_h5_size_reduction_pct"] = round((1.0 - int8_b / h5_b) * 100.0, 2)
        comparisons["int8_vs_h5_compression_ratio"] = round(h5_b / int8_b, 2)

    return {
        "artifacts": artifacts,
        "comparisons": comparisons,
    }


def _build_batches(corpus_texts: Sequence[str], batch_size: int, count: int) -> list[list[str]]:
    """Build deterministic rotating batches across the Korean evaluation corpus."""
    n = len(corpus_texts)
    batches: list[list[str]] = []
    for run_idx in range(count):
        offset = (run_idx * batch_size) % n
        batch = [corpus_texts[(offset + j) % n] for j in range(batch_size)]
        batches.append(batch)
    return batches


def _summarize_timings(
    timings_ms: Sequence[float],
    batch_size: int,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, Any]:
    """Compute latency percentiles, per-text latency, and throughput from raw timings."""
    arr = np.asarray(timings_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean = float(np.mean(arr))
    return {
        "batch_size": batch_size,
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "batch_p50_ms": round(p50, 3),
        "batch_p95_ms": round(p95, 3),
        "batch_p99_ms": round(p99, 3),
        "batch_mean_ms": round(mean, 3),
        "ms_per_text_p50": round(p50 / batch_size, 3),
        "ms_per_text_mean": round(mean / batch_size, 3),
        "throughput_texts_per_sec": round((batch_size * 1000.0) / mean, 2),
        "_raw_batch_p50_ms": p50,
        "_raw_batch_mean_ms": mean,
        "_raw_throughput_texts_per_sec": (batch_size * 1000.0) / mean,
    }


def _strip_internal_fields(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _compute_speedups(
    timings_by_backend: dict[str, dict[str, dict[str, Any]]],
    batch_sizes: Sequence[int],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute pairwise speedup ratios directly from measured unrounded latency metrics."""
    pairs = (
        ("onnx_int8_vs_pytorch_fp32", "onnx-int8", "pytorch-fp32"),
        ("onnx_int8_vs_onnx_fp32", "onnx-int8", "onnx-fp32"),
        ("onnx_fp32_vs_pytorch_fp32", "onnx-fp32", "pytorch-fp32"),
    )
    speedups: dict[str, dict[str, dict[str, float]]] = {}
    for pair_key, fast_backend, base_backend in pairs:
        if fast_backend not in timings_by_backend or base_backend not in timings_by_backend:
            continue
        by_batch: dict[str, dict[str, float]] = {}
        for bs in batch_sizes:
            bs_key = str(bs)
            fast = timings_by_backend[fast_backend][bs_key]
            base = timings_by_backend[base_backend][bs_key]
            by_batch[bs_key] = {
                "p50_speedup": round(base["_raw_batch_p50_ms"] / fast["_raw_batch_p50_ms"], 2),
                "mean_speedup": round(base["_raw_batch_mean_ms"] / fast["_raw_batch_mean_ms"], 2),
                "throughput_speedup": round(
                    fast["_raw_throughput_texts_per_sec"] / base["_raw_throughput_texts_per_sec"],
                    2,
                ),
            }
        speedups[pair_key] = by_batch
    return speedups


def benchmark_tokenization(
    tokenizer: KoBertTokenizer,
    corpus_texts: Sequence[str],
    batch_sizes: Sequence[int],
    seq_len: int,
    mask_mode: str,
    warmup: int,
    runs: int,
) -> dict[str, dict[str, Any]]:
    """Measure standalone SentencePiece + NumPy batch tokenization latency."""
    results: dict[str, dict[str, Any]] = {}
    for bs in batch_sizes:
        warmup_batches = _build_batches(corpus_texts, bs, warmup)
        run_batches = _build_batches(corpus_texts, bs, runs)
        for batch in warmup_batches:
            tokenizer.encode_batch(batch, max_length=seq_len, mask_mode=mask_mode)
        timings_ms: list[float] = []
        for batch in run_batches:
            t0 = time.perf_counter()
            tokenizer.encode_batch(batch, max_length=seq_len, mask_mode=mask_mode)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
        results[str(bs)] = _strip_internal_fields(_summarize_timings(timings_ms, bs, warmup, runs))
    return results


def benchmark_backend(
    predictor: SentimentPredictor,
    corpus_texts: Sequence[str],
    batch_sizes: Sequence[int],
    warmup: int,
    runs: int,
    include_forward_only: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]] | None]:
    """Measure end-to-end (`predict_batch`) and optional pure forward (`predict_scores`) latency."""
    e2e_results: dict[str, dict[str, Any]] = {}
    fwd_results: dict[str, dict[str, Any]] | None = {} if include_forward_only else None

    for bs in batch_sizes:
        warmup_batches = _build_batches(corpus_texts, bs, warmup)
        run_batches = _build_batches(corpus_texts, bs, runs)

        # 1) End-to-end: tokenization + backend forward + response packaging
        for batch in warmup_batches:
            predictor.predict_batch(batch)
        e2e_timings_ms: list[float] = []
        for batch in run_batches:
            t0 = time.perf_counter()
            predictor.predict_batch(batch)
            e2e_timings_ms.append((time.perf_counter() - t0) * 1000.0)
        e2e_results[str(bs)] = _summarize_timings(e2e_timings_ms, bs, warmup, runs)

        # 2) Pure model forward pass on pre-tokenized tensors
        if fwd_results is not None:
            encoded_warmup = [
                predictor.tokenizer.encode_batch(
                    batch, max_length=predictor.seq_len, mask_mode=predictor.mask_mode
                )
                for batch in warmup_batches
            ]
            encoded_runs = [
                predictor.tokenizer.encode_batch(
                    batch, max_length=predictor.seq_len, mask_mode=predictor.mask_mode
                )
                for batch in run_batches
            ]
            for ids, mask, seg in encoded_warmup:
                predictor.backend.predict_scores(ids, mask, seg)
            fwd_timings_ms: list[float] = []
            for ids, mask, seg in encoded_runs:
                t0 = time.perf_counter()
                predictor.backend.predict_scores(ids, mask, seg)
                fwd_timings_ms.append((time.perf_counter() - t0) * 1000.0)
            fwd_results[str(bs)] = _summarize_timings(fwd_timings_ms, bs, warmup, runs)

    return e2e_results, fwd_results


def build_published_llm_api_pricing_reference() -> dict[str, Any]:
    """Compute deterministic cost projections from published vendor LLM API token list prices."""
    in_tok = LLM_INPUT_TOKENS_PER_CLASSIFICATION
    out_tok = LLM_OUTPUT_TOKENS_PER_CLASSIFICATION

    provider_rows: list[dict[str, Any]] = []
    for entry in PUBLISHED_LLM_API_PRICES:
        cost_by_volume: dict[str, float] = {}
        for volume in LLM_VOLUME_EXAMPLES:
            cost_usd = (volume * in_tok / 1_000_000.0) * entry.input_usd_per_1m_tokens + (
                volume * out_tok / 1_000_000.0
            ) * entry.output_usd_per_1m_tokens
            cost_by_volume[str(volume)] = round(cost_usd, 4)

        provider_rows.append(
            {
                "model": entry.model,
                "vendor": entry.vendor,
                "input_usd_per_1m_tokens": entry.input_usd_per_1m_tokens,
                "output_usd_per_1m_tokens": entry.output_usd_per_1m_tokens,
                "cost_usd_per_100k": round(cost_by_volume["100000"], 2),
                "cost_usd_per_1m": round(cost_by_volume["1000000"], 2),
                "cost_usd_by_volume": cost_by_volume,
                "source_url": entry.source_url,
            }
        )

    return {
        "section_type": "analytical_cost_projection_not_measured_benchmark",
        "pricing_as_of": PUBLISHED_LLM_PRICING_AS_OF,
        "disclaimer": LLM_API_COST_DISCLAIMER,
        "formula": (
            "(N * input_tokens_per_classification / 1_000_000 * input_usd_per_1m_tokens) + "
            "(N * output_tokens_per_classification / 1_000_000 * output_usd_per_1m_tokens)"
        ),
        "assumptions": {
            "input_tokens_per_classification": in_tok,
            "input_tokens_rationale": "system instruction + ~25-token Korean sentence",
            "output_tokens_per_classification": out_tok,
            "output_tokens_rationale": "compact JSON sentiment label + score",
            "volume_examples": list(LLM_VOLUME_EXAMPLES),
        },
        "local_self_hosted_baseline": {
            "model": "KoBERT ONNX INT8 (local CPU)",
            "api_token_fee_usd_per_100k": 0.0,
            "api_token_fee_usd_per_1m": 0.0,
            "note": (
                "$0.00 API token fee; host compute and electricity run on the user's "
                "existing hardware."
            ),
        },
        "providers": provider_rows,
    }


def _inspect_thread_config(
    predictors: dict[str, SentimentPredictor],
    requested_threads: int | None,
) -> dict[str, Any]:
    """Inspect actual runtime thread settings across ONNX Runtime and PyTorch."""
    threads: dict[str, Any] = {
        "requested_threads": requested_threads,
    }

    for backend_name, predictor in predictors.items():
        if backend_name.startswith("onnx-") and hasattr(predictor.backend, "session"):
            session = predictor.backend.session
            so = session.get_session_options()
            threads["ort_intra_op_num_threads"] = so.intra_op_num_threads
            threads["ort_inter_op_num_threads"] = so.inter_op_num_threads
            threads["ort_execution_providers"] = list(session.get_providers())
            if so.intra_op_num_threads == 0:
                threads["ort_intra_op_note"] = "0 = ONNX Runtime automatic thread-pool default"
            break

    if "pytorch-fp32" in predictors:
        try:
            import torch

            threads["torch_num_threads"] = torch.get_num_threads()
            threads["torch_num_interop_threads"] = torch.get_num_interop_threads()
        except ImportError:
            pass

    return threads


def evaluate_accuracy_and_parity(
    predictors: dict[str, SentimentPredictor],
    corpus: Sequence[EvaluationSample],
    seq_len: int,
    mask_mode: str,
) -> dict[str, Any]:
    """Evaluate classification accuracy and raw float32 probability parity across backends."""
    texts = [s.text for s in corpus]
    expected_labels = [s.expected_label for s in corpus]

    raw_scores_by_backend: dict[str, np.ndarray] = {}
    labels_by_backend: dict[str, list[str]] = {}

    for backend_name, predictor in predictors.items():
        inputs = predictor.tokenizer.encode_batch(texts, max_length=seq_len, mask_mode=mask_mode)
        scores = np.asarray(predictor.backend.predict_scores(*inputs), dtype=np.float32).reshape(-1)
        pred_labels = ["positive" if float(s) >= 0.5 else "negative" for s in scores]
        raw_scores_by_backend[backend_name] = scores
        labels_by_backend[backend_name] = pred_labels

    reference_backend = (
        "pytorch-fp32"
        if "pytorch-fp32" in raw_scores_by_backend
        else next(iter(raw_scores_by_backend))
    )
    ref_scores = raw_scores_by_backend[reference_backend]
    ref_labels = labels_by_backend[reference_backend]

    backend_reports: dict[str, dict[str, Any]] = {}
    for backend_name, scores in raw_scores_by_backend.items():
        pred_labels = labels_by_backend[backend_name]
        correct = sum(p == e for p, e in zip(pred_labels, expected_labels, strict=True))
        agree = sum(p == r for p, r in zip(pred_labels, ref_labels, strict=True))
        diffs = np.abs(scores - ref_scores)
        backend_reports[backend_name] = {
            "correct": correct,
            "total": len(corpus),
            "accuracy_pct": round((correct / len(corpus)) * 100.0, 2),
            "label_agreement_pct": round((agree / len(corpus)) * 100.0, 2),
            "max_abs_diff": round(float(np.max(diffs)), 8),
            "mean_abs_diff": round(float(np.mean(diffs)), 8),
            "scores": [round(float(s), 6) for s in scores],
            "predicted_labels": pred_labels,
        }

    return {
        "reference_backend": reference_backend,
        "num_samples": len(corpus),
        "backends": backend_reports,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render GitHub-ready Markdown tables from a completed benchmark report."""
    env = report["environment"]
    threads = env["threads"]
    artifacts = report["model_artifacts"]["artifacts"]
    art_comp = report["model_artifacts"]["comparisons"]
    parity = report["accuracy_and_parity"]
    e2e = report["latency_end_to_end"]
    fwd = report.get("latency_model_forward_only")
    tok = report["latency_tokenization_only"]
    pricing = report["published_llm_api_pricing_reference"]

    lines: list[str] = []

    # 1. Environment & Methodology
    lines.append("## Benchmark Environment & Configuration")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Timestamp (UTC) | `{env['timestamp_utc']}` |")
    lines.append(
        f"| Hardware / OS | `{env['cpu_brand']}` ({env['logical_cpu_count']} logical CPUs) / "
        f"`{env['os_system']} {env['architecture']}` |"
    )
    lines.append(
        f"| Runtimes | Python `{env['python_version']}`, "
        f"ONNX Runtime `{env['onnxruntime_version']}`, "
        f"PyTorch `{env['torch_version'] or 'N/A'}` |"
    )
    lines.append(
        f"| Sequence / Mask | `seq_len={env['seq_len']}`, `mask_mode={env['mask_mode']}` |"
    )
    lines.append(
        f"| Iterations | `{env['warmup_runs']}` warmup runs + `{env['measured_runs']}` measured runs "
        f"per `(backend, batch_size)` |"
    )
    thread_bits: list[str] = []
    if "ort_intra_op_num_threads" in threads:
        ort_t = threads["ort_intra_op_num_threads"]
        ort_label = "auto (0)" if ort_t == 0 else str(ort_t)
        thread_bits.append(f"ORT intra-op={ort_label}")
    if "torch_num_threads" in threads:
        thread_bits.append(
            f"PyTorch intra-op={threads['torch_num_threads']} "
            f"(interop={threads['torch_num_interop_threads']})"
        )
    lines.append(f"| Thread Settings | {', '.join(thread_bits) or 'default'} |")
    lines.append(f"| Command | `{env['command']}` |")
    lines.append("")

    # 2. Model Artifact Sizes
    lines.append("## Model Artifact Sizes on Disk")
    lines.append("")
    lines.append("| Artifact | Path | Size (Bytes) | Size (MiB) | Notes |")
    lines.append("| :--- | :--- | ---: | ---: | :--- |")
    artifact_labels = (
        ("pytorch_h5", "Keras/PyTorch FP32 (`.h5`)"),
        ("onnx_fp32", "ONNX FP32 (`.onnx`)"),
        ("onnx_int8", "ONNX Dynamic INT8 (`.onnx`)"),
    )
    for key, label in artifact_labels:
        if key not in artifacts:
            continue
        item = artifacts[key]
        note = (
            "Original fine-tuned weights" if key == "pytorch_h5" else "Self-contained single file"
        )
        if key == "onnx_int8" and "int8_vs_fp32_size_reduction_pct" in art_comp:
            note = (
                f"-{art_comp['int8_vs_fp32_size_reduction_pct']:.2f}% vs FP32 ONNX "
                f"({art_comp['int8_vs_fp32_compression_ratio']:.2f}x smaller)"
            )
        lines.append(
            f"| {label} | `{item['path']}` | {item['size_bytes']:,} | "
            f"{item['size_mib']:.2f} MiB | {note} |"
        )
    lines.append("")

    # 3. Accuracy & Numerical Parity
    ref_name = parity["reference_backend"]
    lines.append(f"## Accuracy & Numerical Parity ({parity['num_samples']}-Sentence Korean Corpus)")
    lines.append("")
    lines.append(
        f"| Backend | Accuracy | Label Agreement vs `{ref_name}` | "
        f"Max Abs Diff vs `{ref_name}` | Mean Abs Diff vs `{ref_name}` |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: |")

    def _fmt_diff(value: float) -> str:
        if value == 0.0:
            return "0.0"
        if value < 1e-4:
            return f"{value:.2e}"
        return f"{value:.6f}"

    for backend_name, stats in parity["backends"].items():
        lines.append(
            f"| `{backend_name}` | {stats['correct']}/{stats['total']} "
            f"({stats['accuracy_pct']:.1f}%) | "
            f"{stats['label_agreement_pct']:.1f}% | "
            f"{_fmt_diff(stats['max_abs_diff'])} | "
            f"{_fmt_diff(stats['mean_abs_diff'])} |"
        )
    lines.append("")

    # 4. End-to-End Inference Latency (Tokenize + Infer)
    lines.append("## End-to-End Inference Latency (Tokenize + Infer via `predict_batch`)")
    lines.append("")
    lines.append(
        "| Backend | Batch Size | Batch p50 (ms) | Batch p95 (ms) | Batch p99 (ms) | "
        "Batch Mean (ms) | ms / Text (p50) | ms / Text (Mean) | Throughput (texts/s) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for backend_name, by_bs in e2e["backends"].items():
        for bs_str, row in by_bs.items():
            lines.append(
                f"| `{backend_name}` | {bs_str} | "
                f"{row['batch_p50_ms']:.3f} | {row['batch_p95_ms']:.3f} | "
                f"{row['batch_p99_ms']:.3f} | {row['batch_mean_ms']:.3f} | "
                f"{row['ms_per_text_p50']:.3f} | {row['ms_per_text_mean']:.3f} | "
                f"{row['throughput_texts_per_sec']:.2f} |"
            )
    lines.append("")

    # 5. Speedup Ratios (End-to-End)
    speedups = e2e["speedups"]
    if speedups:
        lines.append("## End-to-End Speedup Summary")
        lines.append("")
        lines.append(
            "| Batch Size | `onnx-int8` vs `pytorch-fp32` (p50 / mean) | "
            "`onnx-int8` vs `onnx-fp32` (p50 / mean) | "
            "`onnx-fp32` vs `pytorch-fp32` (p50 / mean) |"
        )
        lines.append("| ---: | ---: | ---: | ---: |")

        def _fmt_speedup(pair_key: str, batch_key: str) -> str:
            if pair_key not in speedups or batch_key not in speedups[pair_key]:
                return "—"
            entry = speedups[pair_key][batch_key]
            return f"{entry['p50_speedup']:.2f}x / {entry['mean_speedup']:.2f}x"

        for bs in env["batch_sizes"]:
            bs_str = str(bs)
            lines.append(
                f"| {bs} | {_fmt_speedup('onnx_int8_vs_pytorch_fp32', bs_str)} | "
                f"{_fmt_speedup('onnx_int8_vs_onnx_fp32', bs_str)} | "
                f"{_fmt_speedup('onnx_fp32_vs_pytorch_fp32', bs_str)} |"
            )
        lines.append("")

    # 6. Pure Model Forward Latency + Standalone Tokenization
    if fwd is not None:
        lines.append("## Pure Model Forward Latency (Pre-tokenized `backend.predict_scores`)")
        lines.append("")
        lines.append(
            "| Backend | Batch Size | Batch p50 (ms) | Batch p95 (ms) | Batch p99 (ms) | "
            "Batch Mean (ms) | ms / Text (Mean) | Throughput (texts/s) |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for backend_name, by_bs in fwd["backends"].items():
            for bs_str, row in by_bs.items():
                lines.append(
                    f"| `{backend_name}` | {bs_str} | "
                    f"{row['batch_p50_ms']:.3f} | {row['batch_p95_ms']:.3f} | "
                    f"{row['batch_p99_ms']:.3f} | {row['batch_mean_ms']:.3f} | "
                    f"{row['ms_per_text_mean']:.3f} | {row['throughput_texts_per_sec']:.2f} |"
                )
        lines.append("")

    lines.append("## Standalone Tokenization Overhead (`KoBertTokenizer.encode_batch`)")
    lines.append("")
    lines.append("| Batch Size | Batch p50 (ms) | Batch Mean (ms) | ms / Text (Mean) |")
    lines.append("| ---: | ---: | ---: | ---: |")
    for bs_str, row in tok.items():
        lines.append(
            f"| {bs_str} | {row['batch_p50_ms']:.3f} | {row['batch_mean_ms']:.3f} | "
            f"{row['ms_per_text_mean']:.4f} |"
        )
    lines.append("")

    # 7. Published LLM API Pricing Comparison (STRICTLY SEPARATED)
    assump = pricing["assumptions"]
    local = pricing["local_self_hosted_baseline"]
    lines.append(
        "## Published LLM API Pricing Reference (Analytical Projection — Not Measured API Latency)"
    )
    lines.append("")
    lines.append(f"> **Note:** {pricing['disclaimer']}")
    lines.append("")
    lines.append(
        f"Assumptions (pricing verified as of `{pricing['pricing_as_of']}`): "
        f"`{assump['input_tokens_per_classification']}` input tokens/classification "
        f"({assump['input_tokens_rationale']}) + "
        f"`{assump['output_tokens_per_classification']}` output tokens/classification "
        f"({assump['output_tokens_rationale']})."
    )
    lines.append("")
    lines.append(
        "| Option / Model | Input ($/1M tok) | Output ($/1M tok) | "
        "Est. Cost / 100K | Est. Cost / 1M | Source |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
    lines.append(
        f"| **{local['model']}** | **$0.00** | **$0.00** | "
        f"**$0.00** | **$0.00** | Self-hosted (existing hardware compute/power) |"
    )
    for row in pricing["providers"]:
        lines.append(
            f"| {row['model']} | ${row['input_usd_per_1m_tokens']:.2f} | "
            f"${row['output_usd_per_1m_tokens']:.2f} | "
            f"${row['cost_usd_per_100k']:.2f} | ${row['cost_usd_per_1m']:.2f} | "
            f"[{row['vendor']} Pricing]({row['source_url']}) |"
        )
    lines.append("")

    return "\n".join(lines)


def _normalize_backends(raw_backends: Sequence[str]) -> list[str]:
    parsed: list[str] = []
    for item in raw_backends:
        for part in item.split(","):
            name = part.strip().lower()
            if not name:
                continue
            if name not in VALID_BACKEND_CHOICES:
                raise ValueError(
                    f"Unsupported backend {name!r}; expected one of {VALID_BACKEND_CHOICES}"
                )
            if name not in parsed:
                parsed.append(name)
    if not parsed:
        raise ValueError("At least one backend must be specified.")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark KoBERT Korean sentiment inference across PyTorch FP32, "
            "ONNX FP32, and ONNX INT8 backends and compute published LLM API cost references."
        )
    )
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory containing exported ONNX models and KoBERT tokenizer files.",
    )
    parser.add_argument(
        "--model-repo",
        default="HyeonSang/kobert-sentiment",
        help="Hugging Face repo ID for PyTorch .h5 fallback/metadata lookup.",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=list(VALID_BACKEND_CHOICES),
        help=(
            "Backends to benchmark (space- or comma-separated). "
            f"Choices: {', '.join(VALID_BACKEND_CHOICES)}."
        ),
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 8, 16, 32],
        help="Batch sizes to benchmark (default: 1 8 16 32).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=32,
        help="Fixed token sequence length (default: 32).",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("legacy", "pad"),
        default=DEFAULT_MASK_MODE,
        help=f"Attention mask mode (default: {DEFAULT_MASK_MODE}).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Warmup iterations per (backend, batch_size) before timing (default: 20).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Measured iterations per (backend, batch_size) (default: 100).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional explicit intra-op CPU thread count for ORT and PyTorch (default: runtime default).",
    )
    parser.add_argument(
        "--skip-forward-only",
        action="store_true",
        help="Skip separate pure model forward-only pass and measure end-to-end + tokenization only.",
    )
    parser.add_argument(
        "--output-json",
        default="benchmarks/results.json",
        help="Path to write JSON benchmark report (default: benchmarks/results.json).",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print GitHub-ready Markdown summary tables to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)

    backends = _normalize_backends(args.backends)
    if any(bs < 1 for bs in args.batch_sizes):
        raise ValueError("All --batch-sizes values must be >= 1")
    if args.seq_len < 1:
        raise ValueError("--seq-len must be >= 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.runs < 1:
        raise ValueError("--runs must be >= 1")
    if args.threads is not None and args.threads < 1:
        raise ValueError("--threads must be >= 1 when specified")

    model_dir = Path(args.model_dir)
    corpus_texts = [sample.text for sample in EVALUATION_CORPUS]

    # Configure PyTorch threads only when explicitly requested by --threads.
    if args.threads is not None and "pytorch" in backends:
        import torch

        torch.set_num_threads(args.threads)

    # Load shared standalone tokenizer once from model_dir if available.
    local_vocab_file = model_dir / VOCAB_FILES_NAMES["vocab_file"]
    local_vocab_txt = model_dir / VOCAB_FILES_NAMES["vocab_txt"]
    shared_tokenizer: KoBertTokenizer | None = None
    if local_vocab_file.is_file() and local_vocab_txt.is_file():
        shared_tokenizer = KoBertTokenizer(vocab_file=local_vocab_file, vocab_txt=local_vocab_txt)

    predictors: dict[str, SentimentPredictor] = {}
    for backend_choice in backends:
        predictor = SentimentPredictor(
            model_repo=args.model_repo,
            seq_len=args.seq_len,
            backend=backend_choice,
            model_dir=model_dir,
            intra_op_num_threads=args.threads,
            mask_mode=args.mask_mode,
            tokenizer=shared_tokenizer,
        )
        if shared_tokenizer is None:
            shared_tokenizer = predictor.tokenizer
        predictors[predictor.backend_name] = predictor

    assert shared_tokenizer is not None

    # 1. Accuracy & numerical parity on the 16-sentence Korean evaluation corpus
    accuracy_and_parity = evaluate_accuracy_and_parity(
        predictors=predictors,
        corpus=EVALUATION_CORPUS,
        seq_len=args.seq_len,
        mask_mode=args.mask_mode,
    )

    # 2. Standalone tokenization timing
    tokenization_timings = benchmark_tokenization(
        tokenizer=shared_tokenizer,
        corpus_texts=corpus_texts,
        batch_sizes=args.batch_sizes,
        seq_len=args.seq_len,
        mask_mode=args.mask_mode,
        warmup=args.warmup,
        runs=args.runs,
    )

    # 3. End-to-end & pure model forward latency per backend and batch size
    include_forward_only = not args.skip_forward_only
    e2e_raw: dict[str, dict[str, dict[str, Any]]] = {}
    fwd_raw: dict[str, dict[str, dict[str, Any]]] = {}

    for backend_name, predictor in predictors.items():
        e2e_res, fwd_res = benchmark_backend(
            predictor=predictor,
            corpus_texts=corpus_texts,
            batch_sizes=args.batch_sizes,
            warmup=args.warmup,
            runs=args.runs,
            include_forward_only=include_forward_only,
        )
        e2e_raw[backend_name] = e2e_res
        if fwd_res is not None:
            fwd_raw[backend_name] = fwd_res

    e2e_speedups = _compute_speedups(e2e_raw, args.batch_sizes)
    e2e_clean = {
        backend_name: {bs_str: _strip_internal_fields(stats) for bs_str, stats in by_bs.items()}
        for backend_name, by_bs in e2e_raw.items()
    }

    fwd_section: dict[str, Any] | None = None
    if include_forward_only:
        fwd_speedups = _compute_speedups(fwd_raw, args.batch_sizes)
        fwd_clean = {
            backend_name: {bs_str: _strip_internal_fields(stats) for bs_str, stats in by_bs.items()}
            for backend_name, by_bs in fwd_raw.items()
        }
        fwd_section = {
            "scope": "model_forward_only (pre-tokenized backend.predict_scores)",
            "backends": fwd_clean,
            "speedups": fwd_speedups,
        }

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "environment": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "os_system": platform.system(),
            "architecture": platform.machine(),
            "cpu_brand": _detect_cpu_brand(),
            "logical_cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "onnxruntime_version": _optional_module_version("onnxruntime"),
            "torch_version": _optional_module_version("torch"),
            "numpy_version": np.__version__,
            "seq_len": args.seq_len,
            "mask_mode": args.mask_mode,
            "warmup_runs": args.warmup,
            "measured_runs": args.runs,
            "batch_sizes": list(args.batch_sizes),
            "backends": list(predictors.keys()),
            "threads": _inspect_thread_config(predictors, args.threads),
            "command": _sanitize_command(raw_argv),
        },
        "model_artifacts": collect_model_artifacts(model_dir=model_dir, model_repo=args.model_repo),
        "evaluation_corpus": {
            "num_samples": len(EVALUATION_CORPUS),
            "positive_count": sum(s.expected_label == "positive" for s in EVALUATION_CORPUS),
            "negative_count": sum(s.expected_label == "negative" for s in EVALUATION_CORPUS),
            "samples": [
                {
                    "id": s.sample_id,
                    "expected_label": s.expected_label,
                    "category": s.category,
                    "text": s.text,
                }
                for s in EVALUATION_CORPUS
            ],
        },
        "accuracy_and_parity": accuracy_and_parity,
        "latency_end_to_end": {
            "scope": "end_to_end (tokenize + model forward + response dict via SentimentPredictor.predict_batch)",
            "backends": e2e_clean,
            "speedups": e2e_speedups,
        },
        "latency_model_forward_only": fwd_section,
        "latency_tokenization_only": tokenization_timings,
        "published_llm_api_pricing_reference": build_published_llm_api_pricing_reference(),
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    if args.markdown:
        print(render_markdown(report))
    else:
        print(
            f"Wrote benchmark report to {_sanitize_path(output_path)} "
            f"({len(predictors)} backends, batch_sizes={args.batch_sizes}, "
            f"warmup={args.warmup}, runs={args.runs})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
