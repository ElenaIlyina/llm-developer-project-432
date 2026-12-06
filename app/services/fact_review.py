"""Small, complete batches of statements with typed witnesses from real source text."""

import asyncio
import re
import unicodedata
from dataclasses import replace
from time import monotonic
from typing import Literal

from pydantic import Field, StrictBool, create_model, model_validator

from app.agents.prompts import output_schema
from app.agents.review_prompts import condition_recheck_prompt, fact_review_instructions
from app.rag.context import claim_values
from app.schemas.cards import ContractModel, SourceRef
from app.services.json_utils import EmptyModelResponse
from app.services.structured import StructuredOutputError, structured_response

BATCH_SIZE = 4
MAX_STATEMENTS = 40
REVIEW_TIMEOUT_S = 1200
# Explicit component names are kept separate, including their common inflections.
PARTS = {
    "housing": r"\bкорпус\w*",
    "leg": r"\bножк\w*",
    "cup": r"\bстакан\w*",
    "bowl": r"\bчаш\w*",
    "tank": r"\bбак\w*",
    "motor": r"\b(?:двигател\w*|мотор\w*)",
    "lid": r"\bкрышк\w*",
    "blade": r"\b(?:лезви\w*|нож(?:а|и|ей|ом|ами)?)\b",
    "whisk": r"\bвенчик\w*",
    "handle": r"\bручк\w*",
    "cable": r"\bкабел\w*",
}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def parts(text):
    return {name for name, pattern in PARTS.items() if re.search(pattern, normalized(text))}


def statements(draft, include_labels=False, compact=False):
    result = []
    for field, text in claim_values(draft).items():
        label = (
            field.split("/", 2)[2].replace("~1", "/").replace("~0", "~")
            if field.startswith("/characteristics/")
            else ""
        )
        full_text = label + ": " + text if include_labels and label else text
        fragments = [p.strip() for p in re.split(r"[;!?]|\.(?=\s|$)", text) if p.strip()]
        for fragment in fragments:
            atom = {
                "id": f"a{len(result)}",
                "field": field,
                "text": fragment,
                "field_text": full_text,
            }
            if compact:
                atom["fact"] = {
                    "subject": sorted(parts(label + " " + fragment)) or ["product"],
                    "property": label or field,
                    "value": fragment,
                }
            result.append(atom)
    return result


def validate_witness(decision, atom, context):
    if decision.quote.strip():
        if decision.source_index is None:
            raise ValueError("Quote requires a source")
        source = context["sources"][decision.source_index - 1]["text"]
        if normalized(decision.quote) not in normalized(source):
            raise ValueError("Quote must occur in the selected source")
    if not decision.supported:
        return
    if decision.source_index is None or not decision.quote.strip():
        raise ValueError("An approval requires a source and exact quote")
    if "source_indices" in atom and decision.source_index not in atom["source_indices"]:
        raise ValueError("Approval must use the sources cited for this field")
    label = atom["field"].split("/", 2)[-1] if atom["field"].startswith("/characteristics/") else ""
    required = parts(label + " " + atom["text"])
    if hasattr(decision, "subject") and not required <= parts(decision.subject):
        raise ValueError("Subject must retain every component named in the statement")
    if not required <= parts(decision.quote):
        raise ValueError("Quote about another component cannot support this statement")
    if hasattr(decision, "subject") and not required and parts(decision.subject):
        raise ValueError("Do not introduce a component absent from this statement")


def batch_schema(batch, context):
    indices = tuple(range(1, len(context["sources"]) + 1))
    decomposition = (
        {}
        if context.get("fact_review_version") == 3
        else {
            "subject": (str, Field(min_length=1, max_length=150)),
            "property": (str, Field(min_length=1, max_length=150)),
            "value": (str, Field(min_length=1, max_length=300)),
        }
    )
    decision = create_model(
        "StatementDecision",
        __base__=ContractModel,
        **decomposition,
        supported=(StrictBool, ...),
        source_index=(Literal[indices] | None, ...),
        quote=(str, Field(max_length=600)),
        reason=(str, Field(min_length=1, max_length=150)),
    )

    @model_validator(mode="after")
    def witnesses(self):
        for atom in batch:
            validate_witness(getattr(self, atom["id"]), atom, context)
        return self

    return create_model(
        "StatementReview",
        __base__=ContractModel,
        __validators__={"witnesses": witnesses},
        **{atom["id"]: (decision, ...) for atom in batch},
    )


def condition_refusals(response, batch, context):
    from app.services.quantity_evidence import minimum_orders as orders

    result = []
    for atom in batch:
        decision = getattr(response, atom["id"])
        stated = orders(atom["field_text"])
        reason = orders(decision.reason)
        if decision.supported or not stated or not reason or not reason <= stated:
            continue
        allowed = atom.get("source_indices", range(1, len(context["sources"]) + 1))
        evidence = [
            {"source_index": index, "text": context["sources"][index - 1]["text"]}
            for index in allowed
            if stated <= orders(context["sources"][index - 1]["text"])
        ]
        if evidence:
            result.append(
                {
                    "id": atom["id"],
                    "original_statement": atom["field_text"],
                    "stated_minimum_orders": sorted(stated),
                    "evidence": evidence,
                }
            )
    return result


async def review_batch(reviewer, prompt, schema, batch, context, call):
    used = 0

    async def counted(agent, text):
        nonlocal used
        used += 1
        return await call(agent, text)

    response = await structured_response(reviewer, prompt, schema, call=counted, max_attempts=2)
    if context.get("fact_review_version") in {2, 3} and used < 2:
        contradictions = condition_refusals(response, batch, context)
        if contradictions:
            try:
                response = await structured_response(
                    reviewer,
                    condition_recheck_prompt(prompt, response, contradictions),
                    schema,
                    call=counted,
                    max_attempts=1,
                )
            except (StructuredOutputError, EmptyModelResponse):
                pass  # Retain the valid refusal; code never supplies an approval.
    return response


async def review_statements(agent, context, draft, *, call, audit=None):
    import json

    from app.services.price_evidence import check_prices
    from app.services.quantity_evidence import check_quantities

    atoms = statements(
        draft,
        include_labels=context.get("fact_review_version") in {2, 3},
        compact=context.get("fact_review_version") == 3,
    )
    if not context["sources"] or len(atoms) > MAX_STATEMENTS:
        return [], ["Fact review budget exceeded or no evidence; manual review required"]
    values = claim_values(draft)
    product = {
        "title": draft.title,
        "model": next(
            (v for k, v in draft.characteristics.items() if k.casefold() == "модель"), None
        ),
        "sku": None,
    }
    from app.services.quantity_evidence import target_sku

    product["sku"] = target_sku(draft, context)
    if draft.sources:
        indices = {source["chunk_id"]: i for i, source in enumerate(context["sources"], 1)}
        for atom in atoms:
            atom["source_indices"] = sorted(
                {
                    indices[ref.chunk_id]
                    for ref in draft.sources
                    if atom["field"] in ref.fields and ref.chunk_id in indices
                }
            )
    elif context.get("fact_review_version") == 3:
        # Calibration drafts have no generator citations; expose the allowed scope explicitly.
        for atom in atoms:
            atom["source_indices"] = list(range(1, len(context["sources"]) + 1))
    # Provisional references are used only for rejection; they never grant approval.
    candidates = draft.sources or [
        SourceRef(chunk_id=s["chunk_id"], fields=list(values)) for s in context["sources"]
    ]
    checked, numeric_issues = check_prices(draft, context, candidates)
    checked, quantity_issues = check_quantities(draft, context, checked)
    numeric_issues += quantity_issues
    remaining = {p for ref in checked for p in ref.fields}
    rejected = set(values) - remaining
    issues = list(numeric_issues)
    accepted = {}
    pending = [a for a in atoms if a["field"] not in rejected]
    if context.get("fact_review_version") == 3:
        from types import SimpleNamespace

        from app.services.identity_evidence import compatible_product, identity_quote
        from app.services.simple_quantity_evidence import quantity_quote

        # This precheck is equivalent to the mandatory literal component witness below.
        for atom in pending:
            label = (
                atom["field"].split("/", 2)[-1]
                if atom["field"].startswith("/characteristics/")
                else ""
            )
            required_parts = parts(label + " " + atom["text"])
            present_parts = set().union(
                *(parts(context["sources"][i - 1]["text"]) for i in atom["source_indices"])
            )
            if not required_parts <= present_parts:
                rejected.add(atom["field"])
                issues.append(
                    "Unsupported claim: " + atom["field"] + ": component absent from cited evidence"
                )
        pending = [atom for atom in pending if atom["field"] not in rejected]
        unresolved = []
        for atom in pending:
            proof = None
            for index in atom["source_indices"]:
                if not compatible_product(product, context["sources"][index - 1]):
                    continue
                quote = identity_quote(atom, context["sources"][index - 1])
                method = "literal_identity"
                if quote is None:
                    quote = quantity_quote(atom, context["sources"][index - 1])
                    method = "labelled_quantity"
                if quote:
                    proof = SimpleNamespace(
                        supported=True,
                        source_index=index,
                        quote=quote,
                        reason=(
                            "Identity labels match the source"
                            if method == "literal_identity"
                            else "Labelled quantity and conditions match the source"
                        ),
                    )
                    validate_witness(proof, atom, context)
                    break
            if proof is None:
                unresolved.append(atom)
            else:
                accepted.setdefault(atom["field"], set()).add(proof.source_index)
                if audit is not None:
                    audit.append({"statement": atom, "decision": vars(proof), "method": method})
        pending = unresolved
    evidence = [{"source_index": i, "text": s["text"]} for i, s in enumerate(context["sources"], 1)]
    deadline = monotonic() + REVIEW_TIMEOUT_S
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start : start + BATCH_SIZE]
        schema = batch_schema(batch, context)
        reviewer = agent.clone(
            name="RAGCritic.statements",
            model_settings=replace(agent.model_settings, temperature=0, max_tokens=2048),
            instructions=fact_review_instructions(context, schema),
            output_type=output_schema(schema),
        )
        try:
            response = await asyncio.wait_for(
                review_batch(
                    reviewer,
                    json.dumps(
                        {"statements": batch, "evidence": evidence, "selected_product": product},
                        ensure_ascii=False,
                    ),
                    schema,
                    batch,
                    context,
                    call,
                ),
                timeout=max(0, deadline - monotonic()),
            )
        except TimeoutError:
            for atom in pending[start:]:
                rejected.add(atom["field"])
            issues.append("Statement review time budget exhausted; manual review required")
            break
        except (StructuredOutputError, EmptyModelResponse):
            for atom in batch:
                rejected.add(atom["field"])
                issues.append("Invalid statement review; unsupported claim: " + atom["field"])
            continue
        for atom in batch:
            decision = getattr(response, atom["id"])
            if audit is not None:
                audit.append({"statement": atom, "decision": decision.model_dump()})
            if decision.supported:
                accepted.setdefault(atom["field"], set()).add(decision.source_index)
            else:
                rejected.add(atom["field"])
                issues.append("Unsupported claim: " + atom["field"] + ": " + decision.reason)
    by_source = {}
    for field, indices in accepted.items():
        if field not in rejected:
            for index in sorted(indices):
                by_source.setdefault(index, []).append(field)
    return [
        SourceRef(chunk_id=context["sources"][i - 1]["chunk_id"], fields=paths)
        for i, paths in by_source.items()
    ], list(dict.fromkeys(issues))
