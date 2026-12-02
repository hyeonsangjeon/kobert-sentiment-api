# KoBERT Sentiment API

**Local ~5ms, Zero-API-Cost Korean Sentiment & Tone Classifier — KoBERT ONNX INT8 + FastAPI Batch API + Stdio MCP Server**

**로컬 ~5ms·API 토큰 비용 $0 한국어 감성/톤 분류기 — KoBERT ONNX INT8 FastAPI 배치 서버 + 경량 Stdio MCP 래퍼**

> Self-hosted Korean binary sentiment microservice (`긍정` / `부정`, `positive` / `negative`) backed by [`HyeonSang/kobert-sentiment`](https://huggingface.co/HyeonSang/kobert-sentiment), dynamically quantized to **107.3 MiB INT8 ONNX**, with zero GPU requirement, 1-command Docker Compose, and a zero-dependency Python stdlib MCP server for AI coding agents.
>
> GPU나 상용 LLM API 호출 없이 로컬 CPU에서 한국어 문장의 감성을 고속 분류하는 셀프호스트 마이크로서비스입니다. 단건/배치 FastAPI 서버, 웹 UI, 1-커맨드 Docker Compose, 그리고 외부 패키지 없는 순수 Python 표준 라이브러리 stdio MCP 서버를 함께 제공합니다.

---

## Highlights (핵심 수치 · 실측 기준)

| Metric / 항목 | Measured Result / 실측 결과 | Notes / 비고 |
| :--- | :--- | :--- |
| **Single-text latency (`onnx-int8`, batch 1)** | **4.70 ms** forward p50 / **5.17 ms** end-to-end p50 | Apple M6 CPU, `seq_len=32`, **3.05×** faster than PyTorch FP32 (`15.74 ms`) |
| **Batch-32 throughput (`onnx-int8`)** | **291.8 texts/sec** (**3.31 ms/text** p50) | Single batched ONNX forward pass via `POST /predict/batch` |
| **Model size (INT8 vs FP32)** | **107.27 MiB** (vs 351.87 MiB FP32) | **-69.5%** / **3.28× smaller**, `100%` label parity on 16-sentence corpus |
| **Per-token API cost** | **$0.00 / 1M classifications** | Self-hosted CPU; compare against `$14–$155 / 1M` published LLM API list rates below |
| **Container image** | **706 MB** (`linux/amd64` + `linux/arm64`) | Multi-stage `python:3.11-slim`, baked INT8 ONNX, non-root, ~2s startup |
| **MCP server runtime deps** | **0 external packages** (Python stdlib) | Works with bare `python3 mcp_server.py` (HTTP mode) or `--direct` |

---

## Table of Contents

- [60-Second Quickstart (60초 실행 가이드)](#60-second-quickstart-60초-실행-가이드)
- [API Reference (API 명세)](#api-reference-api-명세)
- [Measured Local Benchmarks (로컬 실측 벤치마크)](#measured-local-benchmarks-로컬-실측-벤치마크)
- [Published LLM API Cost Reference (LLM API 비용 비교)](#published-llm-api-cost-reference-llm-api-비용-비교)
- [AI Agent & MCP Integration (MCP 서버 및 SKILL.md)](#ai-agent--mcp-integration-mcp-서버-및-skillmd)
- [Architecture & Project Structure (아키텍처 및 구조)](#architecture--project-structure-아키텍처-및-구조)
- [Development, Testing & Scope Limits (개발·테스트 및 한계)](#development-testing--scope-limits-개발테스트-및-한계)

---

## 60-Second Quickstart (60초 실행 가이드)

### Option 1: Docker Compose (Recommended / 권장 — 1 Command)

Builds a self-contained non-root `python:3.11-slim` image with the INT8 ONNX model baked in (~2s startup, zero runtime downloads):

```bash
docker compose up -d --build
```

Verify immediately:

```bash
curl -s http://localhost:5000/health
curl -s -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "오늘 날씨가 정말 좋아서 기분이 좋습니다"}'
```

- Web UI (Single + Batch tabs, dark mode): `http://localhost:5000`
- Interactive Swagger UI: `http://localhost:5000/docs`
- Custom port: `PORT=8080 docker compose up -d`

### Option 2: Prebuilt Multi-Arch GHCR Image (`linux/amd64` & `linux/arm64`)

Once published by `.github/workflows/ghcr.yml`, run without cloning or building:

```bash
docker run -d -p 5000:5000 \
  ghcr.io/hyeonsangjeon/fsi-gameday-general-immersion-day:latest
```

*(Note: `.github/workflows/ghcr.yml` publishes to `ghcr.io/${{ github.repository }}`, so if the repository is renamed to `kobert-sentiment-api`, the image path automatically becomes `ghcr.io/hyeonsangjeon/kobert-sentiment-api:latest`.)*

### Option 3: Local Python with `uv` (Python 3.11 / 3.12)

```bash
# 1. Install runtime + export/PyTorch extras (pinned to Python 3.11/3.12 via .python-version)
uv sync --python 3.11 --extra torch

# 2. Export HyeonSang/kobert-sentiment (.h5) -> ONNX FP32 + INT8 & verify numerical parity
uv run python scripts/export_onnx.py --precision both --output-dir models --verify

# 3. Start FastAPI server (auto-selects models/kobert_sentiment_int8.onnx)
uv run uvicorn app:app --host 0.0.0.0 --port 5000
```

> **Pure ONNX Runtime install (no PyTorch / no TensorFlow / no Transformers)**:
> If you already have `models/kobert_sentiment_int8.onnx` and tokenizer files (`tokenizer_78b3253a26.model`, `vocab.txt`), `uv sync --python 3.11` (or `pip install -r requirements.txt`) installs only the 8 lightweight runtime packages.

---

## API Reference (API 명세)

### `POST /predict` — Single Classification (단건 분류)

Supports **both** JSON (`{"text": "..."}` or `{"input_data": "..."}`) and legacy form data (`input_data=...`, used by the Web UI).

```bash
# JSON
curl -s -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "서비스가 너무 느려서 화가 납니다"}'

# Form data (backwards-compatible)
curl -s -X POST http://localhost:5000/predict \
  --data-urlencode "input_data=오늘 날씨가 정말 좋아서 기분이 좋습니다"
```

Response (`200 OK`):

```json
{
  "text": "서비스가 너무 느려서 화가 납니다",
  "sentiment": "부정",
  "label": "negative",
  "confidence": 98.95,
  "raw_score": 0.0105,
  "latency_ms": 5.166,
  "backend": "onnx-int8"
}
```

### `POST /predict/batch` — Batched Classification (배치 분류)

Runs **one** vectorized tokenization + **one** batched ONNX/PyTorch forward pass for `1..MAX_BATCH_SIZE` texts (default max `64`, each text non-empty and `<= 1000` chars):

```bash
curl -s -X POST http://localhost:5000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "이 영화 진짜 재미있다",
      "배송이 너무 늦어서 실망입니다",
      "친절하게 안내해 주셔서 감사합니다"
    ]
  }'
```

Response (`200 OK`):

```json
{
  "results": [
    {"text": "이 영화 진짜 재미있다", "sentiment": "긍정", "label": "positive", "confidence": 98.65, "raw_score": 0.9865},
    {"text": "배송이 너무 늦어서 실망입니다", "sentiment": "부정", "label": "negative", "confidence": 99.01, "raw_score": 0.0099},
    {"text": "친절하게 안내해 주셔서 감사합니다", "sentiment": "긍정", "label": "positive", "confidence": 98.56, "raw_score": 0.9856}
  ],
  "count": 3,
  "backend": "onnx-int8",
  "total_latency_ms": 11.42,
  "avg_latency_ms": 3.807
}
```

Validation status codes:
- `400 Bad Request`: empty/whitespace single text or malformed JSON on `/predict`
- `422 Unprocessable Entity`: empty batch, `len(texts) > MAX_BATCH_SIZE`, blank item, or text exceeding `MAX_TEXT_LENGTH`
- `503 Service Unavailable`: model not loaded

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "backend": "onnx-int8",
  "max_batch_size": 64,
  "max_seq_len": 32
}
```

### Configuration Environment Variables (환경 변수)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `INFERENCE_BACKEND` | `auto` (`onnx-int8` in Docker) | `auto` (`onnx-int8` → `onnx-fp32` → `pytorch`), `onnx-int8`, `onnx-fp32`, or `pytorch` |
| `MODEL_DIR` | `models` (`/app/models` in Docker) | Local directory containing exported `.onnx` and tokenizer files |
| `ONNX_MODEL_PATH` | *(unset)* | Explicit path override to an `.onnx` file |
| `MODEL_REPO` | `HyeonSang/kobert-sentiment` | HuggingFace Hub repository used for export or fallback downloads |
| `MAX_SEQ_LEN` | `32` | Max token sequence length (matches fine-tuned KoBERT default; up to `512`) |
| `MAX_BATCH_SIZE` | `64` | Maximum texts accepted per `POST /predict/batch` call |
| `MAX_TEXT_LENGTH` | `1000` | Maximum character length per input text |
| `ORT_INTRA_OP_THREADS` | `0` (auto) | ONNX Runtime intra-op CPU thread count (`0` or empty = auto) |
| `PORT` | `5000` | Server port |

---

## Measured Local Benchmarks (로컬 실측 벤치마크)

All local numbers below were measured directly on hardware and saved verbatim in [`benchmarks/results.json`](benchmarks/results.json). Reproduce on your own machine:

```bash
uv run python benchmarks/bench_latency.py \
  --warmup 20 --runs 80 \
  --output-json benchmarks/results.json --markdown
```

### Environment & Methodology (측정 환경)

- **Hardware / OS**: `Apple M6` (12 logical CPUs) / `Darwin arm64`
- **Runtime**: Python `3.11.17`, ONNX Runtime `1.32.0`, PyTorch `2.15.0`
- **Config**: `seq_len=32`, `mask_mode=legacy`, `20` warmup runs + `80` measured runs per `(backend, batch_size)`
- **Threads**: ONNX Runtime intra-op = auto (`0`), PyTorch intra-op = `2` (interop = `12`)
- **Timestamp (UTC)**: `2026-12-01T15:37:50Z`

### Model Artifact Size & Numerical Parity (모델 크기 및 정확도 일치율)

Evaluated on a 16-sentence labeled Korean corpus (reviews, customer service, FSI comments):

| Backend / Artifact | Disk Size | Accuracy (16 sentences) | Label Agreement vs PyTorch FP32 | Max Abs Diff | Mean Abs Diff |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `pytorch-fp32` (`.h5` via `h5py`) | 351.93 MiB | 16/16 (100.0%) | 100.0% | `0.0` | `0.0` |
| `onnx-fp32` (`kobert_sentiment_fp32.onnx`) | 351.87 MiB | 16/16 (100.0%) | 100.0% | `7.00e-08` | `3.00e-08` |
| **`onnx-int8` (`kobert_sentiment_int8.onnx`)** | **107.27 MiB** (-69.5%) | **16/16 (100.0%)** | **100.0%** | **`0.004992`** | **`0.001201`** |

### End-to-End Inference Latency & Throughput (토크나이징 + 추론 실측)

| Backend | Batch | Batch p50 (ms) | Batch p95 (ms) | Batch Mean (ms) | ms / Text (p50) | Throughput (texts/s) | Speedup vs PyTorch (p50) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pytorch-fp32` | 1 | 15.741 | 18.785 | 16.185 | 15.741 | 61.79 | 1.00× |
| `onnx-fp32` | 1 | 8.125 | 8.558 | 8.142 | 8.125 | 122.82 | 1.94× |
| **`onnx-int8`** | **1** | **5.166** | **6.531** | **5.309** | **5.166** | **188.36** | **3.05×** |
| `pytorch-fp32` | 8 | 47.658 | 51.869 | 48.406 | 5.957 | 165.27 | 1.00× |
| `onnx-fp32` | 8 | 33.467 | 36.992 | 34.143 | 4.183 | 234.31 | 1.42× |
| **`onnx-int8`** | **8** | **26.486** | **33.723** | **27.620** | **3.311** | **289.64** | **1.80×** |
| `pytorch-fp32` | 16 | 83.692 | 88.988 | 84.604 | 5.231 | 189.12 | 1.00× |
| `onnx-fp32` | 16 | 64.080 | 65.829 | 64.493 | 4.005 | 248.09 | 1.31× |
| **`onnx-int8`** | **16** | **53.641** | **77.356** | **58.252** | **3.353** | **274.67** | **1.56×** |
| `pytorch-fp32` | 32 | 164.725 | 177.990 | 166.515 | 5.148 | 192.18 | 1.00× |
| `onnx-fp32` | 32 | 129.845 | 152.009 | 133.389 | 4.058 | 239.90 | 1.27× |
| **`onnx-int8`** | **32** | **105.784** | **119.294** | **109.679** | **3.306** | **291.76** | **1.56×** |

*Pure model forward latency without tokenization (`onnx-int8`, batch 1): **4.697 ms** p50 / **4.750 ms** mean (**210.5 texts/s**). Standalone `KoBertTokenizer.encode_batch` overhead is **0.009 ms** at batch 1 and **0.006 ms/text** at batch 32.*

---

## Published LLM API Cost Reference (LLM API 비용 비교 · 추정치)

> **Important distinction (중요 구분)**: The table below is a **deterministic arithmetic projection from published vendor list prices** (verified `2026-12`), **NOT** a live LLM API latency benchmark. Cloud LLM API requests also add network RTT and time-to-first-token (TTFT) latency.
>
> 아래 표는 로컬 실측치가 아니라 각 벤더의 공개 단가표(2026-12 확인)를 바탕으로 계산한 토큰 비용 추정치입니다. 상용 LLM API는 네트워크 왕복 지연(RTT)과 첫 토큰 지연(TTFT)도 추가로 발생합니다.

**Projection assumptions**: `80` input tokens per call (compact system prompt + Korean sentence) + `15` output tokens per call (compact JSON sentiment label + score). Formula: `(N × 80 / 10⁶ × input_rate) + (N × 15 / 10⁶ × output_rate)`.

| Option / Model | Input ($/1M tok) | Output ($/1M tok) | Est. Cost / 100K | Est. Cost / 1M | Pricing Source |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **KoBERT ONNX INT8 (local CPU)** | **$0.00** | **$0.00** | **$0.00** | **$0.00** | Self-hosted (uses existing CPU/electricity; zero per-token fee) |
| Gemini 2.5 Flash-Lite | $0.10 | $0.40 | $1.40 | $14.00 | [Google AI Pricing](https://ai.google.dev/gemini-api/docs/pricing) |
| GPT-4o mini | $0.15 | $0.60 | $2.10 | $21.00 | [OpenAI API Pricing](https://developers.openai.com/api/docs/pricing) |
| GPT-4.1 mini | $0.40 | $1.60 | $5.60 | $56.00 | [OpenAI API Pricing](https://developers.openai.com/api/docs/pricing) |
| Gemini 2.5 Flash | $0.30 | $2.50 | $6.15 | $61.50 | [Google AI Pricing](https://ai.google.dev/gemini-api/docs/pricing) |
| Claude Haiku 4.5 | $1.00 | $5.00 | $15.50 | $155.00 | [Anthropic Pricing](https://platform.claude.com/docs/en/about-claude/pricing) |

---

## AI Agent & MCP Integration (MCP 서버 및 `SKILL.md`)

`mcp_server.py` implements **Model Context Protocol (JSON-RPC 2.0 over stdio)** using **only Python's standard library** (zero MCP SDK install needed in HTTP mode). AI coding assistants and agent workflows can classify Korean sentiment locally without burning LLM tokens or sending user text to external APIs.

### Exposed MCP Tools

| Tool Name | Purpose |
| :--- | :--- |
| `classify_korean_sentiment` | Classify a single Korean sentence (`긍정`/`부정`, `label`, `confidence`, `raw_score`, `latency_ms`) |
| `classify_korean_sentiment_batch` | Classify `1..64` Korean texts in one batched inference call + aggregate `summary` (`positive_count`, `negative_count`, `positive_ratio`) |
| `sentiment_service_health` | Check local API readiness, active backend (`onnx-int8`, `onnx-fp32`, `pytorch-fp32`), and batch/sequence limits |

### MCP Client Configuration (Claude Code / Copilot CLI / Claude Desktop / Cursor)

**HTTP mode (recommended — talks to a warm `docker compose up` or `uvicorn` instance using bare `python3`)**:

```json
{
  "mcpServers": {
    "kobert-sentiment": {
      "command": "python3",
      "args": ["/path/to/repo/mcp_server.py", "--api-url", "http://127.0.0.1:5000"]
    }
  }
}
```

**Standalone `--direct` mode (no separate HTTP server; loads local ONNX model in-process)**:

```json
{
  "mcpServers": {
    "kobert-sentiment": {
      "command": "uv",
      "args": [
        "run", "--project", "/path/to/repo",
        "python", "/path/to/repo/mcp_server.py",
        "--direct", "--model-dir", "/path/to/repo/models"
      ]
    }
  }
}
```

See [`SKILL.md`](SKILL.md) for complete agent trigger guidance, non-goals, and copy-paste recipes.

---

## Architecture & Project Structure (아키텍처 및 구조)

```mermaid
flowchart LR
    Client["HTTP Client / Web UI"] --> API["FastAPI (app.py + schemas.py)"]
    Agent["AI Agent"] -->|JSON-RPC stdio| MCP["mcp_server.py (stdlib)"]
    MCP -->|HTTP / --direct| API
    API --> Pred["SentimentPredictor (model.py)"]
    Pred --> Tok["KoBertTokenizer (tokenizer.py · SentencePiece)"]
    Pred --> ORT["OnnxRuntimeBackend (INT8 / FP32)"]
    Pred -.->|fallback| PT["PyTorchBackend (direct h5py loader)"]
    HF["HuggingFace: HyeonSang/kobert-sentiment (.h5)"] -->|scripts/export_onnx.py| ORT
```

Key architectural upgrades over the legacy TensorFlow/GPU stack:
- **No TensorFlow dependency**: `backends.py` loads all 201 tensors of `fsi_comment_sentiment_model.h5` directly via `h5py` into PyTorch (`strict=True`), and `scripts/export_onnx.py` exports self-contained FP32 + dynamically quantized INT8 ONNX graphs.
- **Zero-`transformers` runtime**: `KoBertTokenizer` uses pure `sentencepiece` + Python stdlib + `numpy`, so the production Docker runtime installs only 8 small packages (~706 MB total including the baked 107 MiB INT8 model, down from the legacy ~6 GB `linux/amd64` TensorFlow GPU image).
- **Multi-arch Docker**: Stage 1 (`--platform=$BUILDPLATFORM`) exports the architecture-independent `.onnx` natively on the build host; Stage 2 builds cleanly for both `linux/amd64` and `linux/arm64`.

```text
├── app.py                        # FastAPI server (POST /predict, POST /predict/batch, GET /health, create_app DI)
├── schemas.py                    # Pydantic v2 strict validation schemas
├── model.py                      # SentimentPredictor facade (auto backend routing, single + batch inference)
├── backends.py                   # OnnxRuntimeBackend (FP32/INT8) + PyTorchBackend (direct Keras .h5 loader)
├── tokenizer.py                  # Standalone SentencePiece KoBertTokenizer (single + vectorized batch encoding)
├── mcp_server.py                 # Pure-stdlib JSON-RPC 2.0 stdio MCP server (HTTP + --direct modes)
├── SKILL.md                      # AI agent skill guide for Korean sentiment/tone routing
├── scripts/
│   └── export_onnx.py            # H5 -> PyTorch -> ONNX FP32 -> Dynamic INT8 exporter + parity verifier
├── benchmarks/
│   ├── bench_latency.py          # Reproducible local CPU latency/throughput benchmark + API cost calculator
│   └── results.json              # Measured Apple M6 benchmark artifact
├── static/
│   └── index.html                # Single + Batch Tailwind CSS web UI (dark mode)
├── tests/                        # Deterministic offline unit, API, backend, and subprocess MCP E2E tests
├── Dockerfile                    # Multi-stage multi-arch exporter -> slim non-root ONNX INT8 runtime
├── docker-compose.yml            # 1-command local deployment
├── pyproject.toml                # uv/Python 3.11-3.12 packaging, optional [torch]/[dev], ruff & pytest config
├── requirements.txt              # Lightweight runtime dependencies (no torch/tf/transformers)
├── .github/workflows/
│   ├── ci.yml                    # Python 3.11 & 3.12 lint + offline pytest CI
│   └── ghcr.yml                  # Multi-arch GHCR container build & publish workflow
└── LICENSE                       # MIT
```

---

## Development, Testing & Scope Limits (개발·테스트 및 한계)

### Running Offline Tests & Lint

All non-slow unit, FastAPI validation, backend, and real subprocess MCP E2E tests run **100% offline** with zero HuggingFace downloads or PyTorch requirement:

```bash
uv sync --python 3.11 --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -v -m "not slow"
```

### Known Scope & Limitations (적용 범위 및 한계)

- **Binary polarity only (`긍정` / `부정`)**: Fine-tuned for Korean comment sentiment polarity — use an LLM when you need multi-class emotion taxonomies, aspect extraction, or nuanced sarcasm reasoning.
- **Short-text optimization (`seq_len=32`)**: The fine-tuned model weights (`HyeonSang/kobert-sentiment`) were trained on short Korean sentences with `seq_len=32` and legacy masking (`mask_mode="legacy"`). Longer reviews are truncated at `MAX_SEQ_LEN` tokens unless chunked by the caller.
- **Historical provenance**: This repository originated as a 2022 AWS FSI GameDay / General Immersion Day Korean comment sentiment workshop and was modernized into a FastAPI + ONNX INT8 + MCP microservice.

## License

[MIT](LICENSE)

