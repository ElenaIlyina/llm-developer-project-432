"""Measure reviewer mistakes against human-labelled claims, without generating cards."""

import argparse
import asyncio
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from openai.types.shared import Reasoning

from app.agents.prompts import rag_critic_agent
from app.core.config import settings
from app.evals.judge import judge_card
from app.schemas.cards import CardDraft
from app.services.critic_review import review_claims
from app.services.rag_pipeline import screened_model_call

ROOT = Path(__file__).resolve().parents[2]


async def measure(cases, repeat=1, fact_review_version=0, checkpoint=None, reviewers=("judge", "critic")):
    rows = []
    for case in cases:
        for attempt in range(1, repeat + 1):
            draft = CardDraft.model_validate(case["card"])
            context = {"sources": case["sources"], "citation_protocol": "per_field_v2"}
            if fact_review_version:
                context["fact_review_version"] = fact_review_version
            for reviewer in reviewers:
                start = monotonic()
                row = {
                    "case": case["id"],
                    "reviewer": reviewer,
                    "attempt": attempt,
                    "expected_unsupported": case["unsupported_fields"],
                }
                try:
                    if reviewer == "judge":
                        verdict = await judge_card(draft.model_dump(), context)
                        row["verdict"] = verdict.model_dump()
                        unsupported = sorted(verdict.unsupported_fields)
                        consistent = verdict.grounded == (not unsupported)
                    else:
                        audit = []
                        refs, issues = await review_claims(
                            rag_critic_agent.clone(
                                model=settings.llm_service_model or settings.llm_model,
                                model_settings=replace(
                                    rag_critic_agent.model_settings,
                                    reasoning=Reasoning(effort="none")
                                    if settings.llm_service_disable_thinking
                                    else None,
                                ),
                            ),
                            context,
                            draft,
                            call=screened_model_call, audit=audit,
                        )
                        from app.rag.context import claim_fields

                        if any(issue.startswith(("Invalid critic report", "Invalid statement review")) for issue in issues):
                            raise ValueError("Invalid critic report")
                        covered = {p for ref in refs for p in ref.fields}
                        unsupported = sorted(claim_fields(draft) - covered)
                        consistent = not issues or bool(unsupported)
                        row["issues"] = issues
                        if audit:
                            row["statement_reviews"] = audit
                    row.update(
                        unsupported_fields=unsupported,
                        matches_label=consistent
                        and unsupported == sorted(case["unsupported_fields"]),
                    )
                except Exception as exc:
                    row.update(error=type(exc).__name__, matches_label=None)
                row["duration_ms"] = round((monotonic() - start) * 1000)
                rows.append(row)
                if checkpoint is not None:
                    checkpoint.write_text(json.dumps({"rows": rows, "in_progress": True}, ensure_ascii=False, indent=2) + "\n")
                print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {}
    for reviewer in reviewers:
        measured = [r for r in rows if r["reviewer"] == reviewer]
        known = [r for r in measured if r["matches_label"] is not None]
        summary[reviewer] = {
            "attempts": len(measured),
            "errors": len(measured) - len(known),
            "matches": sum(r["matches_label"] for r in known),
            "accuracy": sum(r["matches_label"] for r in known) / len(known) if known else None,
        }
    return {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "fact_review_version": fact_review_version,
            "review_model": settings.llm_service_model or settings.llm_model,
            "service_disable_thinking": settings.llm_service_disable_thinking,
        },
        "method": "Frozen human-labelled factual claims; labels excluded from model input",
        "rows": rows,
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--reviewers", nargs="+", choices=["judge", "critic"], default=["judge", "critic"])
    parser.add_argument("--case-file", type=Path, default=ROOT / "evals/reviewer_cases.json")
    parser.add_argument("--fact-review-version", type=int, choices=[0, 1, 2, 3], default=3)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.output.exists():
        parser.error("Use a positive repeat count and a new output path")
    cases = json.loads(args.case_file.read_text())
    if args.cases:
        unknown = set(args.cases) - {c["id"] for c in cases}
        if unknown:
            parser.error("Unknown cases: " + ", ".join(sorted(unknown)))
        cases = [c for c in cases if c["id"] in args.cases]
    result = asyncio.run(measure(cases, args.repeat, args.fact_review_version, args.output, tuple(args.reviewers)))
    result["cases"] = cases
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
