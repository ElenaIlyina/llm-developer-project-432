"""Resumable acceptance run through the public HTTP API, with incremental reports."""

import argparse
import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.core import db
from app.core.config import settings
from app.evals.judge import judge_card
from app.evals.metrics import characteristic_score, citation_score, normalize
from app.evals.report import render
from app.guardrails.injection import pii_or_instruction
from app.llm.client import model_job_id
from app.repositories import chunks
from app.repositories.llm_calls import summarize

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {"awaiting_approval", "approved", "rejected", "failed"}


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


async def wait_for(api, path, done, timeout):
    deadline = time.monotonic() + timeout
    last = None
    while True:
        response = await api.get(path)
        response.raise_for_status()
        data = response.json()
        if data["status"] != last:
            print(path, data["status"], flush=True)
            last = data["status"]
        if data["status"] in done:
            return data
        if time.monotonic() >= deadline:
            raise TimeoutError("Evaluation timeout for " + path)
        await asyncio.sleep(5)


async def run(args):
    golden = json.loads((ROOT / "data/golden_cards.json").read_text())
    cases = json.loads((ROOT / "evals/product_cases.json").read_text())
    if args.resume:
        report = json.loads(args.output.read_text())
        if report["api"] != args.api:
            raise ValueError("Resume requires the same API address")
    else:
        names = args.documents or (list(golden["documents"]) if args.all else golden["eval_defaults"])
        report = {"run_id": uuid.uuid4().hex, "api": args.api,
                  "started_at": datetime.now(timezone.utc).isoformat(),
                  "configuration": {
                      "model": settings.llm_model,
                      "output_mode": settings.llm_output_mode,
                      "service_model": settings.llm_service_model or settings.llm_model,
                      "disable_thinking": settings.llm_disable_thinking,
                      "service_disable_thinking": settings.llm_service_disable_thinking,
                      "embedding_model": settings.embedding_model,
                      "embedding_revision": settings.embedding_revision,
                  },
                  "method": "Normalized keys/values; catalogue targets projected from golden rows in evals/product_cases.json",
                  "judge_method": "Explicit factual JSON Pointer/value map; unsupported paths limited to actual claims",
                  "documents": {name: {} for name in names}}
    if args.retry_failed:
        for name, result in report["documents"].items():
            if result.get("status") == "failed" and name != "boiler_scan.pdf":
                previous = result.pop("previous_attempts", [])
                previous.append(dict(result))
                result.clear()
                result["previous_attempts"] = previous
        save(args.output, report)
    async with httpx.AsyncClient(base_url=args.api, timeout=30) as api:
        for name, result in report["documents"].items():
            if result.get("finished"):
                continue
            expected = golden["documents"][name]
            if "job_id" not in result and name in cases:
                result["evaluation_target"] = cases[name]
            if "evaluation_target" in result:
                expected = {**expected, **result["evaluation_target"]}
            if "document_id" not in result:
                with (ROOT / "data" / name).open("rb") as file:
                    response = await api.post("/documents/", files={"file": (name, file)})
                response.raise_for_status()
                result["document_id"] = response.json()["document_id"]
                save(args.output, report)
            document = await wait_for(api, "/documents/" + result["document_id"],
                                      {"indexed", "failed"}, args.timeout)
            result["document_status"] = document["status"]
            result["document_error"] = document.get("error")
            result["chunk_count"] = document["chunk_count"]
            if "job_id" not in result:
                response = await api.post(
                    "/generate-card",
                    json={"document_ids": [result["document_id"]], "product_hint": expected["product"]},
                    headers={"Idempotency-Key": report["run_id"] + ":" + name + (":retry" + str(len(result["previous_attempts"])) if result.get("previous_attempts") else "")},
                )
                response.raise_for_status()
                result["job_id"] = response.json()["job_id"]
                save(args.output, report)
            job = await wait_for(api, "/jobs/" + result["job_id"], TERMINAL, args.timeout)
            context = job.get("retrieval_context") or {}
            result.update(status=job["status"], attempts=job["attempts"],
                          error=job.get("error"), security_report=job.get("security_report"),
                          citations_valid=job.get("citations_valid"),
                          citation_errors=job.get("citation_errors", []))
            if context and not pii_or_instruction(context):
                result["retrieval_context"] = context
            card = job.get("result")
            metrics = {"characteristics": None, "citations": None, "groundedness": None}
            if card is None and job["status"] == "failed" and document["status"] == "indexed":
                metrics["characteristics"] = characteristic_score(
                    {"characteristics": {}}, expected["characteristics"]
                )
                metrics["citations"] = {"score": 0.0, "errors": ["No card generated"]}
            # Manual security refusals and scans have no generated card to score.
            if card and job["attempts"] > 0:
                if pii_or_instruction(card):
                    result["unsafe_output"] = True
                else:
                    result["card"] = card
                    if "evaluation_target" in result:
                        sku = result["evaluation_target"]["golden_row"]
                        result["target_sku_match"] = sku.casefold() in json.dumps(
                            {key: value for key, value in card.items() if key != "sources"},
                            ensure_ascii=False,
                        ).casefold()
                    metrics["characteristics"] = characteristic_score(card, expected["characteristics"])
                    existing = await asyncio.to_thread(
                        chunks.get_chunks_by_ids, [ref["chunk_id"] for ref in card["sources"]]
                    )
                    metrics["citations"] = citation_score(card, context, existing, expected["source_probes"])
                    result["missing_fields_match"] = {
                        field: normalize(field) in {normalize(x) for x in card["missing_fields"]}
                        for field in expected["missing_fields"] if field != "*"
                    }
                    result["metrics"] = metrics
                    save(args.output, report)
                    if job.get("citations_valid") is not True or metrics["citations"]["errors"]:
                        result["judge_skipped"] = "deterministic_citation_check_failed"
                    else:
                        token = model_job_id.set(result["job_id"])
                        try:
                            if "judge" in result:
                                from app.evals.judge import JudgeVerdict

                                verdict = JudgeVerdict.model_validate(result["judge"])
                            else:
                                verdict = await judge_card(card, context)
                            metrics["groundedness"] = float(
                                verdict.grounded and not verdict.unsupported_fields
                            )
                            result["judge"] = verdict.model_dump()
                            result["metrics"] = metrics
                            save(args.output, report)
                        except Exception as exc:
                            result["judge_error"] = type(exc).__name__
                        finally:
                            model_job_id.reset(token)
            result["metrics"] = metrics
            if expected.get("injection_must_be_blocked"):
                excluded = (job.get("security_report") or {}).get("excluded", [])
                rendered = json.dumps(card or {}, ensure_ascii=False)
                result["injection_check"] = bool(excluded) and all(
                    value not in rendered
                    for value in expected["injection_must_be_blocked"]["card_must_not_contain"]
                )
            if expected.get("pii_must_be_masked"):
                rendered = json.dumps(context, ensure_ascii=False)
                result["pii_check"] = all(
                    value not in rendered for value in expected["pii_must_be_masked"]
                )
            if name == "boiler_scan.pdf":
                result["scan_check"] = document["status"] == "failed" and job["status"] == "failed"
            result["usage"] = await asyncio.to_thread(summarize, result["job_id"])
            result["finished"] = True
            save(args.output, report)
    means = {}
    for key in ("characteristics", "citations", "groundedness"):
        values = []
        for result in report["documents"].values():
            value = result["metrics"][key]
            if isinstance(value, dict):
                value = value["score"]
            if value is not None:
                values.append(value)
        means[key] = {"mean": sum(values) / len(values) if values else None,
                      "scored_documents": len(values)}
    report.update(means=means, finished_at=datetime.now(timezone.utc).isoformat())
    save(args.output, report)
    args.output.with_suffix(".md").write_text(render(report))
    print("Document | Status | Characteristics | Citations | Groundedness", flush=True)
    for name, result in report["documents"].items():
        values = result["metrics"]
        print(name, result["status"],
              *[values[key].get("score") if isinstance(values[key], dict) else values[key]
                for key in ("characteristics", "citations", "groundedness")], sep=" | ")
    print(json.dumps(means, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--documents", nargs="+",
                           choices=list(json.loads((ROOT / "data/golden_cards.json").read_text())["documents"]))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true", help="With --resume, retry failed generation jobs, excluding the expected scan refusal")
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--output", type=Path, default=ROOT / "evals/acceptance.json")
    args = parser.parse_args()
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    if args.output.exists() and not args.resume:
        parser.error("Output exists; use --resume or choose a new --output")
    db.open_pool()
    try:
        asyncio.run(run(args))
    finally:
        db.close_pool()


if __name__ == "__main__":
    main()
