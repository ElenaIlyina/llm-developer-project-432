"""Bounded format repair, distinct from transport retries and critic regeneration."""

import copy
import json
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError, create_model
from pydantic_core import PydanticUndefined

from app.agents.prompts import field_repair_agent, generator_agent, repair_prompt
from app.agents.review_prompts import field_patch_prompt
from app.core.config import settings
from app.core.logging import get_logger
from app.llm import client
from app.schemas.cards import CardDraft, ContractModel
from app.services.json_utils import EmptyModelResponse, JSONResponseError, parse_json_object

T = TypeVar("T", bound=BaseModel)
ModelCall = Callable[[Any, str], Awaitable[Any]]
log = get_logger(__name__)


class StructuredOutputError(ValueError):
    """All format-repair attempts have been used up."""


def _object(raw: Any) -> dict:
    if isinstance(raw, BaseModel):
        return raw.model_dump()
    if isinstance(raw, dict):
        return raw
    return parse_json_object(raw)


def _error_text(exc: ValidationError | JSONResponseError) -> str:
    if isinstance(exc, ValidationError):
        return json.dumps(
            exc.errors(include_url=False, include_input=False, include_context=False),
            ensure_ascii=False,
        )
    return str(exc)


def _raw_text(raw: Any) -> str:
    if isinstance(raw, BaseModel):
        return raw.model_dump_json()
    return raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)


def _single_invalid_field(exc: ValidationError, data: dict) -> str | None:
    fields = {error["loc"][0] if error["loc"] else None for error in exc.errors()}
    if len(fields) == 1:
        field = next(iter(fields))
        if field in CardDraft.model_fields and field in data:
            return field
    return None


async def structured_response(
    agent,
    prompt: str,
    model: type[T],
    *,
    call: ModelCall | None = None,
    max_attempts: int | None = None,
) -> T:
    call = call or client.run_agent
    budget = settings.llm_structured_max_attempts if max_attempts is None else max_attempts
    if budget < 1:
        raise ValueError("max_attempts must be positive")
    next_prompt = prompt
    for attempt in range(1, budget + 1):
        raw = await call(agent, next_prompt)
        data = None
        try:
            data = _object(raw)
            return model.model_validate(data)
        except EmptyModelResponse:
            # Empty output is a clear error, not an invented empty card.
            raise
        except (JSONResponseError, ValidationError) as exc:
            error = _error_text(exc)
            if attempt == budget:
                raise StructuredOutputError(
                    f"Invalid {model.__name__} after {budget} attempts: {error}"
                ) from exc
            if model is CardDraft and isinstance(exc, ValidationError) and data is not None:
                field = _single_invalid_field(exc, data)
                if field is not None:
                    return await repair_card_field(
                        data,
                        field,
                        error,
                        context=prompt,
                        agent=agent,
                        call=call,
                        max_attempts=budget - attempt,
                    )
            log.info("structured_repair", role=agent.name, attempt=attempt)
            next_prompt = repair_prompt(prompt, _raw_text(raw), error, model)
    raise AssertionError("unreachable")


async def repair_card_field(
    draft: dict | CardDraft,
    field: str,
    instruction: str,
    *,
    context: str = "",
    agent=None,
    call: ModelCall | None = None,
    max_attempts: int | None = None,
) -> CardDraft:
    if field not in CardDraft.model_fields:
        raise ValueError(f"Unknown card field: {field}")
    data = draft.model_dump() if isinstance(draft, CardDraft) else copy.deepcopy(draft)
    if field not in data:
        raise ValueError(f"Draft does not contain field: {field}")
    info = copy.deepcopy(CardDraft.model_fields[field])
    info.default = PydanticUndefined
    info.default_factory = None
    patch_model = create_model(
        f"Repair_{field}",
        __base__=ContractModel,
        **{field: (info.annotation, info)},
    )
    patch_agent = field_repair_agent(agent or generator_agent, field, patch_model)
    prompt = field_patch_prompt(context, data, field, instruction)
    log.info("structured_field_repair", field=field, role=patch_agent.name)
    patch = await structured_response(
        patch_agent,
        prompt,
        patch_model,
        call=call,
        max_attempts=max_attempts,
    )
    data[field] = patch.model_dump()[field]
    try:
        return CardDraft.model_validate(data)
    except ValidationError as exc:
        raise StructuredOutputError(
            f"Field repair did not produce a valid card: {_error_text(exc)}"
        ) from exc


async def run_agent(agent, prompt):
    return await client.run_agent(agent, prompt)


CardValidationError = StructuredOutputError


async def validate_or_retry(facts: str, max_attempts: int | None = None) -> CardDraft:
    class ResponseCard(CardDraft):
        pass

    response = await structured_response(generator_agent, facts, ResponseCard,
                                         call=run_agent, max_attempts=max_attempts)
    return CardDraft.model_validate(response.model_dump())


async def regenerate_field(draft: CardDraft, field: str, instruction: str) -> CardDraft:
    if field not in CardDraft.model_fields:
        raise ValueError(f"Unknown card field: {field}")
    prompt = field_patch_prompt("", draft.model_dump(), field, instruction)
    replacement = await structured_response(generator_agent, prompt, CardDraft, call=run_agent)
    return CardDraft.model_validate({**draft.model_dump(), field: replacement.model_dump()[field]})


def confidence_gate(draft: CardDraft) -> str:
    return "needs_review" if draft.confidence < settings.confidence_threshold else "done"
