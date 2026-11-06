"""LLM-клиент как слой: обёртка над OpenAI Agents SDK с таймаутом и ретраями.

Единственное место в приложении, которое знает про LLM API:
retry-политика, таймаут, различие ошибок 429/5xx/4xx — всё здесь.
Сервисы вызывают run_agent() и не знают про провайдера.
"""
import asyncio
import random

from agents import (
    Agent,
    Runner,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)

_client_ready = False


def setup_llm() -> None:
    """Инициализация OpenAI-compatible клиента (LM Studio / Ollama / OpenRouter).

    Вызывается один раз на процесс. Идемпотентна.
    """
    global _client_ready
    if _client_ready:
        return

    client = AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_s,
    )
    set_default_openai_client(client)

    # Локальные серверы говорят на Chat Completions, а не на новом Responses API.
    set_default_openai_api("chat_completions")

    # Иначе SDK шлёт телеметрию на api.openai.com и падает с 401 на не-OpenAI ключе.
    set_tracing_disabled(True)

    _client_ready = True


def _retryable(exc: Exception) -> bool:
    """Повтор уместен только для временных проблем: сеть, таймаут, 429, 5xx.

    4xx (кроме 429) — ошибка самого запроса, второй раз не поможет.
    """
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


def _backoff(attempt: int) -> float:
    """Экспоненциальная задержка с кап-потолком и случайной вариацией (jitter)."""
    base = min(2 ** attempt * 0.5, 8.0)
    return base * (1 + random.random() * 0.25)


async def run_agent(agent: Agent, prompt: str):
    """Запустить агента с ретраями: экспоненциальная задержка + jitter.

    Ретраится только вызов LLM — не вся бизнес-задача (это работа очереди/workflow).
    """
    setup_llm()
    last_error: Exception | None = None

    for attempt in range(1, settings.llm_max_retries + 1):
        try:
            result = await asyncio.wait_for(
                Runner.run(agent, prompt), timeout=settings.llm_timeout_s
            )
            return result.final_output
        except Exception as exc:  # noqa: BLE001 — надо перехватывать всё
            last_error = exc
            if attempt == settings.llm_max_retries or not _retryable(exc):
                log.error(
                    "llm_call_gave_up",
                    agent=agent.name,
                    attempt=attempt,
                    error=repr(exc),
                )
                raise
            delay = _backoff(attempt)
            log.warning(
                "llm_call_will_retry",
                agent=agent.name,
                attempt=attempt,
                backoff_s=round(delay, 2),
                error=repr(exc),
            )
            await asyncio.sleep(delay)

    assert last_error is not None
    raise last_error
