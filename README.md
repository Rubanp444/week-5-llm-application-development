# Week 5 – LLM Application Development

A small FastAPI backend demonstrating provider SDK calls, streaming, usage tracking, retry handling, async concurrency, function tools, conversation memory and API-key protection.

## Project layout

```text
app/
  config.py       Environment-based settings
  llm.py          OpenAI and Anthropic calls, streaming and usage logs
  reliability.py  Retry policy and bounded async question runner
  tools.py        Tool schemas, implementations and reusable tool loop
  memory.py       Conversation history and token-budget trimming
  main.py         FastAPI routes, authentication and CORS
 tests/
  test_assessment.py
.env.example
requirements.txt
```

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your own provider keys and a private API key to `.env`. Never commit `.env`.

## Run the API

```bash
uvicorn app.main:app --reload
```

The public health endpoint is `GET /health`. All other API routes require `X-API-Key`.

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/sessions \
  -H 'Content-Type: application/json' -H 'X-API-Key: change-this-development-key' \
  -d '{"title":"Customer support"}'
```

For the streaming endpoint, use `curl -N` so the server-sent events are displayed as they arrive:

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' -H 'X-API-Key: change-this-development-key' \
  -d '{"message":"Explain async Python in a few sentences."}'
```

## Run tests

```bash
pytest -q
pytest --cov=app --cov-report=term-missing
```

Tests use a mocked LLM client and do not require paid API calls. Coverage should be measured locally; no coverage figure is claimed in advance.

## Assessment notes

### Task 1 – SDK calls, streaming and cost

`ask_openai` and `ask_claude` use the official SDK client interfaces. The OpenAI streaming generator records time to first content chunk. `count_tokens` and `ensure_token_limit` use tiktoken to enforce an input budget, while usage records are appended to `usage.jsonl`; `/usage` totals today's recorded tokens and estimated cost. The included price table is deliberately limited to the configured GPT-4o-mini model. Update it from the provider's current pricing before using it for billing decisions. Anthropic usage is logged, but its cost is left unset until an explicit pricing table is configured.

### Task 2 – reliability and async

`call_with_retry` retries provider 429 and 5xx exceptions up to five attempts with exponential delays. The async runner uses `asyncio.gather` and a semaphore of three; an individual failure is returned with its question rather than cancelling the other requests. Retry jitter can be added with Tenacity's `wait_random_exponential` if the deployment needs randomized delays.

### Task 3 – tools and memory

The three tools have JSON schemas and validate their inputs in the implementation. Tool results preserve the provider's `tool_call_id`, and independent calls in a round are executed concurrently. `Conversation` stores role/content messages and trims older turns to fit a configurable token budget. A summarizer callback can be supplied to replace the fallback text summary with an LLM-generated summary.

### Task 4 – secured FastAPI backend

The API uses Pydantic request models, `Depends` for settings and the LLM client, constant-time API-key comparison, a public health route and a two-origin CORS allowlist. The session store is in memory for this exercise; it will reset when the process restarts. The tests override the LLM dependency so they remain deterministic and offline.

## Design decisions and limitations

- Secrets are loaded from environment variables and are not stored in source control.
- The sample API uses an in-memory session store; use a database for multi-worker or persistent deployments.
- The streaming demonstration uses the synchronous OpenAI client. For high-throughput production workloads, use `AsyncOpenAI` and an async stream iterator.
- The usage log is a local JSON Lines file and is suitable for the exercise, not concurrent distributed accounting.
- The expected timings in the assessment PDF are examples. Actual latency depends on network, provider load, model and prompt size.
