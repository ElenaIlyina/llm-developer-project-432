"""Explain unsupported claims and recheck contradictory literal-keyword refusals."""

import json
import re
import unicodedata
from dataclasses import replace
from typing import Literal

from pydantic import Field, create_model, model_validator

from app.agents.prompts import output_schema
from app.agents.review_prompts import literal_recheck_prompt, review_instructions
from app.rag.context import claim_values
from app.schemas.cards import ContractModel, SourceRef
from app.services.citation_assignments import assignment_schema
from app.services.json_utils import EmptyModelResponse
from app.services.structured import StructuredOutputError, structured_response


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def review_schema(draft, context):
    fields = tuple(claim_values(draft))
    indices = tuple(range(1, len(context["sources"]) + 1))
    assignments = assignment_schema(draft, context)
    rejection = create_model(
        "RejectedClaim", __base__=ContractModel,
        field=(Literal[fields], ...),
        reason=(str, Field(min_length=1, max_length=300)),
        source_index=(Literal[indices] | None, ...),
        quote=(str, Field(max_length=1200)),
    )

    @model_validator(mode="after")
    def consistent(self):
        unsupported = {p for p, ids in self.assignments.model_dump().items() if not ids}
        rejected = [item.field for item in self.rejections]
        if len(set(rejected)) != len(rejected) or set(rejected) != unsupported:
            raise ValueError("Explain each unsupported field exactly once; no other rejections")
        for item in self.rejections:
            if item.source_index is None:
                if item.quote:
                    raise ValueError("Quote requires source_index")
            elif not item.quote or normalized(item.quote) not in normalized(
                context["sources"][item.source_index - 1]["text"]
            ):
                raise ValueError("Rejection quote must occur in the selected source")
        return self

    return create_model(
        "EvidenceReview", __base__=ContractModel,
        __validators__={"consistent": consistent},
        assignments=(assignments, ...),
        rejections=(list[rejection], Field(max_length=len(fields))),
    )


def literal_refusals(review, draft, context):
    values = claim_values(draft)
    matches = []
    for item in review.rejections:
        if not item.field.startswith("/seo/keywords/"):
            continue
        term = normalized(values[item.field])
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        indices = [
            index for index, source in enumerate(context["sources"], 1)
            if re.search(pattern, normalized(source["text"]))
        ]
        if indices:
            matches.append({"field": item.field, "value": values[item.field],
                            "source_indices": indices})
    return matches


async def review_claims(agent, context, draft, *, call, audit=None):
    if context.get("fact_review_version") in {1, 2, 3}:
        from app.services.fact_review import review_statements

        return await review_statements(agent, context, draft, call=call, audit=audit)
    schema = review_schema(draft, context)
    reviewer = agent.clone(
        name="RAGCritic.evidence",
        model_settings=replace(agent.model_settings, temperature=0),
        instructions=review_instructions(context, schema),
        output_type=output_schema(schema),
    )
    payload = {
        "claims": claim_values(draft),
        "evidence": [
            {**{k: v for k, v in source.items() if k not in {"chunk_id", "document_id"}},
             "source_index": index}
            for index, source in enumerate(context["sources"], 1)
        ],
    }
    prompt = json.dumps(payload, ensure_ascii=False)
    try:
        result = await structured_response(reviewer, prompt, schema, call=call, max_attempts=2)
    except (StructuredOutputError, EmptyModelResponse):
        return [], ["Invalid critic report; unsupported claim: " + p for p in claim_values(draft)]

    matches = literal_refusals(result, draft, context)
    if matches:
        repair = literal_recheck_prompt(prompt, result, matches)
        try:
            result = await structured_response(reviewer, repair, schema, call=call, max_attempts=1)
        except (StructuredOutputError, EmptyModelResponse):
            pass  # Preserve the first valid refusal; never invent supporting evidence.

    by_source = {}
    for path, indices in result.assignments.model_dump().items():
        for index in dict.fromkeys(indices):
            by_source.setdefault(index, []).append(path)
    refs = [SourceRef(chunk_id=context["sources"][index - 1]["chunk_id"], fields=paths)
            for index, paths in by_source.items()]
    issues = [
        "Unsupported claim: " + item.field + ": " + item.reason
        + (f" [source {item.source_index}: {item.quote}]" if item.source_index else "")
        for item in result.rejections
    ]
    return refs, issues
