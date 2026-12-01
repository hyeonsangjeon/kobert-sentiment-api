---
name: kobert-korean-sentiment
description: Classify Korean text sentiment/tone (positive/negative, 긍정/부정) locally via KoBERT ONNX INT8 MCP tools or HTTP API with zero LLM API token cost. Use for Korean customer reviews, comments, CS tickets, feedback triage, or privacy-preserving local batch classification (1-64 texts per call).
---

# KoBERT Korean Sentiment Classifier

Local binary Korean sentiment classifier (`긍정`/`positive` vs. `부정`/`negative`) backed by `HyeonSang/kobert-sentiment` running on ONNX Runtime INT8 (with FP32 and PyTorch fallbacks) over a zero-dependency stdlib stdio MCP server or local FastAPI HTTP service.

## When to Use This Skill

- **High-volume Korean polarity triage**: Scoring product reviews, app comments, survey responses, or CS tickets in batches (up to 64 texts per call).
- **Zero LLM token spend**: Offloading repetitive positive/negative Korean checks from frontier LLM APIs to a local CPU classifier.
- **Privacy-preserving / offline processing**: Keeping user-generated Korean text strictly on `localhost` without external API calls.
- **Agent routing & pre-filtering**: Rapidly separating negative feedback for deeper LLM root-cause analysis while passing clear positives through.

## When NOT to Use This Skill

- **Multi-class emotion taxonomies**: Only outputs binary polarity (`positive`/`negative`), not fine-grained emotions (anger, sadness, joy, neutral, urgency).
- **Sarcasm-heavy or long documents without chunking**: The KoBERT classifier uses a fixed 32-token sequence window (`max_seq_len=32`). Split multi-sentence documents into short sentences before classifying, or escalate nuanced/sarcastic passages to an LLM.
- **Non-Korean text**: Trained on Korean comments; English or mixed non-Korean text is out of domain.
- **Aspect-based sentiment**: Cannot assign separate sentiments to multiple entities inside the same sentence.

## Available MCP Tools

| Tool | Purpose | Input | Key Response Fields |
| --- | --- | --- | --- |
| `sentiment_service_health` | Verify readiness, active backend, and limits | `{}` | `status`, `model_loaded`, `backend` (`onnx-int8` \| `onnx-fp32` \| `pytorch-fp32`), `max_batch_size`, `max_seq_len` |
| `classify_korean_sentiment` | Classify a single Korean sentence/comment | `{"text": "<1-1000 chars>"}` | `text`, `sentiment` (`긍정`/`부정`), `label` (`positive`/`negative`), `confidence` (`0-100`), `raw_score` (`0-1`), `latency_ms`, `backend` |
| `classify_korean_sentiment_batch` | Classify 1–64 Korean texts in one batched call | `{"texts": ["...", "..."]}` | `results[]`, `count`, `backend`, `total_latency_ms`, `avg_latency_ms`, `summary` (`positive_count`, `negative_count`, `positive_ratio`) |

### Recommended Agent Workflow

1. Call `sentiment_service_health` once at the start of a batch job to confirm the local service is reachable and inspect `max_batch_size`.
2. Prefer `classify_korean_sentiment_batch` whenever you have 2 or more texts; chunk inputs larger than 64 items into slices of 64.
3. Strip empty strings and keep each item under 1,000 characters (and ideally short sentences matching the 32-token window).
4. Treat low-confidence scores (e.g., `confidence < 65` or `raw_score` in `0.35..0.65`) as ambiguous/neutral-leaning and escalate only those edge cases to an LLM if precision matters.

## MCP Client Setup

### Mode 1: HTTP Mode (Recommended — Pure Python Stdlib)

Start the local FastAPI server once (requires no MCP SDK or third-party packages on the client side):

```bash
docker compose up -d
# Or locally with uv:
# uv run uvicorn app:app --host 127.0.0.1 --port 5000
```

`mcp_server.py` runs on bare `python3` with zero external dependencies and forwards requests to `KOBERT_API_URL` (default `http://127.0.0.1:5000`).

#### Claude Code

```bash
claude mcp add kobert-sentiment -- python3 /path/to/repo/mcp_server.py --api-url http://127.0.0.1:5000
```

Or project `.mcp.json`:

```json
{
  "mcpServers": {
    "kobert-sentiment": {
      "command": "python3",
      "args": ["/path/to/repo/mcp_server.py"],
      "env": {
        "KOBERT_API_URL": "http://127.0.0.1:5000"
      }
    }
  }
}
```

#### GitHub Copilot CLI (`~/.copilot/mcp-config.json`)

```json
{
  "mcpServers": {
    "kobert-sentiment": {
      "type": "local",
      "command": "python3",
      "args": ["/path/to/repo/mcp_server.py"],
      "env": {
        "KOBERT_API_URL": "http://127.0.0.1:5000"
      }
    }
  }
}
```

#### Claude Desktop (`claude_desktop_config.json`) & Cursor (`.cursor/mcp.json`)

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

### Mode 2: Standalone `--direct` Mode (No Separate HTTP Server)

Loads `SentimentPredictor` lazily in-process on the first tool call. Requires the project's `uv` environment (for `onnxruntime`, `sentencepiece`, and `numpy`):

```json
{
  "mcpServers": {
    "kobert-sentiment": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/repo",
        "run",
        "python",
        "mcp_server.py",
        "--direct"
      ],
      "env": {
        "INFERENCE_BACKEND": "auto"
      }
    }
  }
}
```

You can also pass `--model-dir /path/to/models` and `--backend onnx-int8|onnx-fp32|pytorch`, or set `KOBERT_MCP_MODE=direct`.

## Direct HTTP `curl` Fallback

If MCP is unavailable, call the FastAPI service directly:

```bash
# Health check
curl -s http://127.0.0.1:5000/health

# Single prediction (JSON)
curl -s -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "배송도 빠르고 품질이 정말 만족스럽습니다."}'

# Single prediction (legacy form data)
curl -s -X POST http://127.0.0.1:5000/predict \
  -d "input_data=배송도 빠르고 품질이 정말 만족스럽습니다."

# Batched prediction (1-64 texts)
curl -s -X POST http://127.0.0.1:5000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "정말 친절하고 빠르게 해결해 주셨어요.",
      "포장이 찢어져서 왔고 응대도 너무 실망스럽습니다."
    ]
  }'
```
