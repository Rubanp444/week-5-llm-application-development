import json
import logging
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

import anthropic
import tiktoken
from openai import OpenAI

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)
USAGE_LOG = Path("usage.jsonl")
PRICING_PER_MILLION = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}


def count_tokens(messages: list[dict[str, Any]], model: str = "gpt-4o-mini") -> int:
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    total = 0
    for message in messages:
        total += 4
        for value in message.values():
            if isinstance(value, str):
                total += len(encoding.encode(value))
    return total + 2


def ensure_token_limit(messages: list[dict[str, Any]], limit: int, model: str = "gpt-4o-mini") -> int:
    token_count = count_tokens(messages, model)
    if token_count > limit:
        raise ValueError(f"Request contains {token_count} tokens; limit is {limit}")
    return token_count


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = PRICING_PER_MILLION.get(model)
    if rates is None:
        return 0.0
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


def log_usage(provider: str, model: str, input_tokens: int, output_tokens: int, cost: float) -> None:
    entry = {
        "date": date.today().isoformat(),
        "provider": provider,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": round(cost, 8),
    }
    with USAGE_LOG.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(entry) + "\n")


def get_openai_client(settings: Settings | None = None) -> OpenAI:
    config = settings or get_settings()
    if not config.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured")
    return OpenAI(api_key=config.openai_api_key)


def get_anthropic_client(settings: Settings | None = None) -> anthropic.Anthropic:
    config = settings or get_settings()
    if not config.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured")
    return anthropic.Anthropic(api_key=config.anthropic_api_key)


def ask_openai(prompt: str, client: Any | None = None, settings: Settings | None = None) -> dict[str, Any]:
    config = settings or get_settings()
    llm = client or get_openai_client(config)
    response = llm.chat.completions.create(
        model=config.openai_model,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.choices[0].message.content or ""
    usage = response.usage
    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0
    cost = estimate_cost(config.openai_model, input_tokens, output_tokens)
    log_usage("openai", config.openai_model, input_tokens, output_tokens, cost)
    return {"answer": answer, "model": config.openai_model, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "cost_usd": cost}


def ask_claude(prompt: str, system: str, client: Any | None = None,
               settings: Settings | None = None) -> dict[str, Any]:
    config = settings or get_settings()
    llm = client or get_anthropic_client(config)
    response = llm.messages.create(
        model=config.anthropic_model,
        max_tokens=1000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = "".join(block.text for block in response.content if getattr(block, "type", None) == "text")
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    log_usage("anthropic", config.anthropic_model, input_tokens, output_tokens, 0.0)
    return {"answer": answer, "model": config.anthropic_model, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "cost_usd": None}


def stream_openai(prompt: str, client: Any | None = None,
                  settings: Settings | None = None):
    config = settings or get_settings()
    llm = client or get_openai_client(config)
    started = time.perf_counter()
    first_token_at = None
    stream = llm.chat.completions.create(
        model=config.openai_model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )
    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            if first_token_at is None:
                first_token_at = time.perf_counter() - started
                logger.info("Time to first token: %.3fs", first_token_at)
            yield content


def get_daily_usage() -> dict[str, float | int]:
    total_tokens = 0
    total_cost = 0.0
    if USAGE_LOG.exists():
        for line in USAGE_LOG.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("date") == date.today().isoformat():
                total_tokens += int(entry.get("total_tokens", 0))
                total_cost += float(entry.get("cost_usd", 0))
    return {"date": date.today().isoformat(), "total_tokens": total_tokens,
            "cost_usd": round(total_cost, 8)}
