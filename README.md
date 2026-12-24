# Mini Inference Engine

A lightweight, CPU-compatible educational LLM serving engine built with Python, PyTorch, Hugging Face Transformers, and FastAPI. It implements concurrent request submission, FIFO scheduling, a single inference worker, cooperative cancellation, and standalone KV-cache experiments.

Inspired by the architectural principles of vLLM and SGLang, this project explores request scheduling, concurrent request handling, model serving, cooperative cancellation, and KV-cached autoregressive decoding.

## Features

- Pretrained model loading and greedy text generation
- Structured inference requests, responses, and performance metrics
- Thread-safe FIFO request scheduling
- Dedicated background inference worker
- Concurrent request submission and response routing
- Condition-based scheduling without idle polling
- Queued and running request cancellation
- Graceful engine shutdown
- FastAPI endpoints with request validation and logging
- Standalone text streaming support
- KV cache performance benchmarking
- Automated unit and integration tests

## Architecture

```text
HTTP Client
     |
FastAPI Server
     |
Inference Engine
     |
     +-- Scheduler
     |     +-- FIFO Queue
     |     +-- Request Registry
     |     +-- Lock / Condition
     |
     +-- Background Worker
           |
           +-- Inference Runner
                 |
                 +-- Tokenizer
                 +-- Language Model
```

The scheduler manages request states and execution order. A dedicated background worker retrieves pending requests and executes generation through the inference runner.

Multiple callers can submit requests concurrently, while model execution remains sequential. Per-request synchronization events allow callers to wait for their corresponding results.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The default model is `HuggingFaceTB/SmolLM2-135M-Instruct`. Model weights are downloaded from Hugging Face when required.

## Running the Server

```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

http://127.0.0.1:8000/docs

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health check |
| POST | `/generate` | Generate text and return inference metrics |

Example request body:

```json
{
  "prompt": "Explain artificial intelligence.",
  "max_new_tokens": 50
}
```

The response includes a unique request ID, generated text, input and output token counts, generation latency, total runner latency, and token throughput. Runner latency excludes time spent waiting in the scheduler queue. The server accepts 1–256 new tokens per request (default: 50); the engine's default caller timeout is 30 seconds.

## KV Cache Benchmark

A standalone greedy decoding experiment compares autoregressive generation with and without KV caching.

**Experimental setup**

- Model: SmolLM2-135M-Instruct
- Hardware: Local CPU
- Decoding: Greedy
- Warm-up: Both decoding methods
- Repetitions: Three per configuration
- Reported latency: Median
- Fixed generated token budgets (EOS stopping disabled for the benchmark)
- Default model loading precision; FP32 verification is a separate experiment

| Tokens | Without cache | With cache | Speedup |
|---:|---:|---:|---:|
| 10 | 1.387 s | 0.397 s | 3.49x |
| 30 | 6.257 s | 0.934 s | 6.70x |
| 60 | 21.973 s | 1.866 s | 11.78x |

Run the benchmark:

```bash
python benchmark_decoding.py
```

KV caching reduces redundant computation by reusing previously computed attention keys and values.

These results measure standalone decoding performance, not end-to-end serving throughput.

### Numerical Precision Investigation

Cached and uncached greedy decoding exhibited token divergence at generation step 29. Inspection of the corresponding logits revealed closely competing token scores and tied maximum values in the cached execution.

At step 29, the uncached top logit was 27.375, with a top-two margin of 0.125; the cached path had four tied leading logits at 27.125. A follow-up FP32 run was reported to match all 30 generated tokens, supporting a precision-dependent explanation for this prompt (not a universal correctness proof).

Consequently, the longer-generation benchmark results should not be interpreted as comparisons of strictly identical generated sequences.

```bash
python verify_decoding.py
```

## Testing

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

Recorded local test results (before final repository cleanup):

| Test category | Passed |
|---|---:|
| Scheduler unit tests | 7/7 |
| Engine integration tests | 3/3 |
| FastAPI integration tests | 3/3 |
| Total | 13/13 |

Execution time: 17.861 seconds.

Tests cover request scheduling, lifecycle transitions, duplicate request rejection, cancellation, concurrent request handling, response routing, HTTP generation, and input validation.

## Project Structure

```text
mini-inference/
├── engine/
│   ├── __init__.py
│   ├── core.py
│   ├── runner.py
│   ├── scheduler.py
│   └── schemas.py
├── tests/
│   ├── __init__.py
│   ├── test_engine.py
│   ├── test_scheduler.py
│   └── test_server.py
├── benchmark_decoding.py
├── verify_decoding.py
├── server.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations and Future Work

- Model execution is sequential; continuous batching is not implemented.
- The serving engine relies on Hugging Face Transformers for model generation.
- Manual KV-cached decoding is implemented as a standalone experiment.
- Streaming and cancellation are not exposed through the scheduled HTTP interface.
- Request timeouts do not automatically cancel generation.
- Request history is retained without automatic eviction.
- The engine is intended for a single start/stop lifecycle; restart and concurrent lifecycle operations are not supported.
- No authentication, bounded queue, or production load testing. Fresh dependency installation and Docker packaging are not verified.
- Paged attention, custom GPU kernels, and distributed inference are outside the current scope.

This is an educational inference systems project rather than a production-grade inference runtime.
