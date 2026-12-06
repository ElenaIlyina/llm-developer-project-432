"""Independent groundedness assessment over sanitized evidence."""

import json
from dataclasses import replace
from typing import Literal

from openai.types.shared import Reasoning
from pydantic import Field, StrictBool, create_model

from app.agents.prompts import (
    generator_agent,
    output_schema,
)
from app.agents.review_prompts import judge_instructions
from app.core.config import settings
from app.guardrails.injection import pii_or_instruction
from app.rag.context import claim_values
from app.schemas.cards import CardDraft, ContractModel
from app.services.rag_pipeline import screened_model_call
from app.services.structured import structured_response


class JudgeVerdict(ContractModel):
    grounded: StrictBool
    unsupported_fields: list[str] = Field(default_factory=list)


async def judge_card(card: dict, context: dict) -> JudgeVerdict:
    if pii_or_instruction(card):
        return JudgeVerdict(grounded=False, unsupported_fields=["/output_safety"])
    claims = claim_values(CardDraft.model_validate(card))
    verdict_schema = create_model(
        "ScopedJudgeVerdict", __base__=JudgeVerdict,
        unsupported_fields=(list[Literal[tuple(claims)]], Field(default_factory=list)),
    )
    agent = generator_agent.clone(
        name="EvaluationJudge",
        model=settings.llm_service_model or settings.llm_model,
        model_settings=replace(
            generator_agent.model_settings, max_tokens=512, temperature=0,
            reasoning=Reasoning(effort="none") if settings.llm_service_disable_thinking else None,
        ),
        instructions=judge_instructions(context, verdict_schema),
        output_type=output_schema(verdict_schema),
    )
    return await structured_response(
        agent, json.dumps({"claims": claims, "evidence": context["sources"]}, ensure_ascii=False),
        verdict_schema, call=screened_model_call, max_attempts=1,
    )
