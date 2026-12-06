"""Record and summarize model usage without storing prompts or responses."""

from app.core.db import connection
from app.llm.cost import cost_for


def record_call(job_id, model, operation, input_tokens, output_tokens, duration_ms, status, request_id=None):
    cost = None
    if input_tokens is not None and output_tokens is not None:
        cost = cost_for(model, input_tokens, output_tokens)
    with connection() as conn:
        conn.execute(
            """INSERT INTO model_calls
                (job_id, model, operation, input_tokens, output_tokens, cost, duration_ms, status, request_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (job_id, model, operation, input_tokens, output_tokens, cost, duration_ms, status, request_id),
        )


def summarize(job_id: str) -> dict:
    with connection() as conn:
        rows = conn.execute(
            """SELECT model, count(*), sum(input_tokens), sum(output_tokens),
                      CASE WHEN count(*) FILTER (WHERE cost IS NULL)=0 THEN sum(cost) END,
                      count(*) FILTER (WHERE cost IS NULL)
               FROM model_calls WHERE job_id=%s GROUP BY model ORDER BY model""",
            (job_id,),
        ).fetchall()
    return {"models": [
        {"model": row[0], "calls": row[1], "input_tokens": int(row[2]) if row[2] is not None else None,
         "output_tokens": int(row[3]) if row[3] is not None else None,
         "cost": str(row[4]) if row[4] is not None else None, "unpriced_calls": row[5]}
        for row in rows
    ]}
