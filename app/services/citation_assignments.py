"""Require an explicit evidence decision for every frozen card field."""

import json
from dataclasses import replace
from typing import Literal

from pydantic import Field, create_model

from app.agents.prompts import output_schema
from app.agents.review_prompts import assignment_instructions
from app.rag.context import claim_fields, claim_values
from app.schemas.cards import ContractModel, SourceRef
from app.services.json_utils import EmptyModelResponse
from app.services.structured import StructuredOutputError, structured_response


def assignment_schema(draft, context):
    identifiers = tuple(range(1, len(context["sources"]) + 1))
    if not identifiers:
        raise ValueError("Citation assignment requires evidence")
    identifier = Literal[identifiers]
    return create_model(
        "FieldEvidence",
        __base__=ContractModel,
        **{
            path: (
                list[identifier],
                Field(max_length=len(identifiers),
                      description="Confirmed source_index numbers for this field; [] means unsupported"),
            )
            for path in sorted(claim_fields(draft))
        },
    )


async def assign_sources(agent, context, draft, *, call, critic=False):
    schema = assignment_schema(draft, context)
    binder = agent.clone(
        name="RAGCritic.evidence" if critic else "RAGGenerator.evidence",
        instructions=assignment_instructions(context, critic, schema),
        output_type=output_schema(schema),
        model_settings=(replace(agent.model_settings, temperature=0)
                        if context.get("citation_protocol") == "per_field_v2"
                        else agent.model_settings),
    )
    payload = {
        "card": draft.model_dump(exclude={"sources"}),
        "evidence": [
            {**{key: value for key, value in source.items() if key != "chunk_id"},
             "source_index": index}
            for index, source in enumerate(context["sources"], start=1)
        ],
    }
    if context.get("citation_protocol") == "per_field_v2":
        payload.pop("card")
        payload["claims"] = claim_values(draft)
    try:
        result = await structured_response(
            binder, json.dumps(payload, ensure_ascii=False), schema, call=call, max_attempts=2
        )
    except (StructuredOutputError, EmptyModelResponse):
        return [], sorted(claim_fields(draft))
    references, unsupported = {}, []
    for path, identifiers in result.model_dump().items():
        if not identifiers:
            unsupported.append(path)
        for source_index in dict.fromkeys(identifiers):
            chunk_id = context["sources"][source_index - 1]["chunk_id"]
            references.setdefault(chunk_id, []).append(path)
    return [
        SourceRef(chunk_id=chunk_id, fields=paths)
        for chunk_id, paths in references.items()
    ], unsupported
