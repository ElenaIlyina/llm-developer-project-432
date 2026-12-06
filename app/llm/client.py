"""LLM-клиент как слой: обёртка над OpenAI Agents SDK с таймаутом и ретраями.

Единственное место в приложении, которое знает про LLM API:
retry-политика, таймаут, различие ошибок 429/5xx/4xx — всё здесь.
Сервисы вызывают run_agent() и не знают про провайдера.
"""

import asyncio
import random
from contextvars import ContextVar
from time import monotonic

from agents import (
    Agent,
    AgentOutputSchemaBase,
    Runner,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from app.core.config import settings
from app.core.logging import get_logger
from app.core.request_context import request_id

log = get_logger(__name__)

_client_ready = False
model_job_id: ContextVar[str | None] = ContextVar("model_job_id", default=None)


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
        max_retries=0,  # Retry budget is owned by run_agent, not nested SDK loops.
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
    if isinstance(exc, (APIConnectionError, APITimeoutError, TimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or 500 <= exc.status_code < 600
    return False


def _backoff(attempt: int) -> float:
    """Экспоненциальная задержка с кап-потолком и случайной вариацией (jitter)."""
    base = min(2**attempt * 0.5, 8.0)
    return base * (1 + random.random() * 0.25)


async def run_agent(agent: Agent, prompt: str):
    """Запустить агента с ретраями: экспоненциальная задержка + jitter.

    Ретраится только вызов LLM — не вся бизнес-задача (это работа Temporal activity).
    """
    setup_llm()
    last_error: Exception | None = None

    job_id = model_job_id.get()
    model = getattr(agent, "model", None)
    if not isinstance(model, str):
        model = settings.llm_model

    async def audit(start, status, usage=None):
        duration = round((monotonic() - start) * 1000)
        log.info("llm_call_finished", agent=agent.name, model=model,
                 job_id=job_id, duration_ms=duration, status=status)
        if job_id is not None or request_id() is not None:
            from app.repositories.llm_calls import record_call

            await asyncio.to_thread(
                record_call, job_id, model, agent.name,
                getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
                duration, status, request_id=request_id(),
            )

    for attempt in range(1, settings.llm_max_retries + 1):
        start = monotonic()
        log.info("llm_call_start", agent=agent.name, attempt=attempt, job_id=job_id)
        try:
            result = await asyncio.wait_for(
                Runner.run(agent, prompt), timeout=settings.llm_timeout_s
            )
        except asyncio.CancelledError:
            await audit(start, "cancelled")
            raise
        except Exception as exc:
            await audit(start, "failed")
            last_error = exc
            if attempt == settings.llm_max_retries or not _retryable(exc):
                log.error(
                    "llm_call_gave_up",
                    agent=agent.name,
                    attempt=attempt,
                    error=type(exc).__name__,
                )
                raise
            delay = _backoff(attempt)
            log.warning(
                "llm_call_will_retry",
                agent=agent.name,
                attempt=attempt,
                backoff_s=round(delay, 2),
                error=type(exc).__name__,
            )
            await asyncio.sleep(delay)
        else:
            usage = getattr(getattr(result, "context_wrapper", None), "usage", None)
            await audit(start, "ok", usage)
            return result.final_output

    assert last_error is not None
    raise last_error


class RawJSONOutputSchema(AgentOutputSchemaBase):
    """Send a schema, retaining raw text for validation/repair in the service layer."""

    def __init__(self, name: str, schema: dict):
        self._name = name
        self._schema = schema

    def is_plain_text(self) -> bool:
        return False

    def name(self) -> str:
        return self._name

    def json_schema(self) -> dict:
        return self._schema

    def is_strict_json_schema(self) -> bool:
        # Dynamic characteristic names are outside OpenAI strict JSON Schema's subset.
        return False

    def validate_json(self, json_str: str) -> str:
        return json_str
