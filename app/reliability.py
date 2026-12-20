import asyncio
import logging
import random
import time
from typing import Any, Awaitable, Callable

from openai import APIStatusError, AsyncOpenAI, RateLimitError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


def is_retryable_llm_error(error: BaseException) -> bool:
    if isinstance(error, RateLimitError):
        return True
    status_code = getattr(error, "status_code", None)
    return status_code == 429 or (isinstance(status_code, int) and 500 <= status_code < 600)


def log_before_retry(retry_state: Any) -> None:
    error = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning("Attempt %s failed (%s); waiting %.1fs",
                   retry_state.attempt_number, type(error).__name__, retry_state.next_action.sleep)


@retry(
    retry=retry_if_exception(is_retryable_llm_error),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(5),
    before_sleep=log_before_retry,
    reraise=True,
)
def call_with_retry(call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return call(*args, **kwargs)


async def ask_async(client: AsyncOpenAI, question: str, model: str = "gpt-4o-mini") -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": question}],
    )
    return response.choices[0].message.content or ""


async def run_questions(client: AsyncOpenAI, questions: list[str], limit: int = 3) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(limit)

    async def run_one(question: str) -> dict[str, Any]:
        async with semaphore:
            try:
                answer = await ask_async(client, question)
                return {"question": question, "answer": answer, "error": None}
            except Exception as error:
                logger.exception("Question failed: %s", question)
                return {"question": question, "answer": None, "error": str(error)}

    started = time.perf_counter()
    results = await asyncio.gather(*(run_one(question) for question in questions))
    return {"results": results, "elapsed_seconds": time.perf_counter() - started}


async def compare_execution(client: AsyncOpenAI, questions: list[str]) -> dict[str, float]:
    started = time.perf_counter()
    for question in questions:
        try:
            await ask_async(client, question)
        except Exception:
            logger.exception("Sequential question failed: %s", question)
    sequential = time.perf_counter() - started
    parallel = await run_questions(client, questions, limit=3)
    return {"sequential_seconds": sequential,
            "parallel_seconds": parallel["elapsed_seconds"]}


def backoff_explanation() -> str:
    return (
        "Exponential backoff increases the delay after each failed attempt, commonly doubling it.\n"
        "This gives a busy service time to recover instead of sending repeated immediate requests.\n"
        "Jitter adds a small random delay so many clients do not retry at exactly the same time.\n"
        "Together, backoff and jitter reduce retry storms while keeping transient failures recoverable."
    )
