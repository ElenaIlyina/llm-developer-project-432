from dataclasses import asdict

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.core.db import connection
from app.parsers.types import Chunk


def replace_chunks(conn, document_id: str, chunks: list[Chunk]) -> None:
    if any(chunk.document_id != document_id for chunk in chunks):
        raise ValueError("Chunk belongs to another document")
    conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
    with conn.cursor() as cursor:
        cursor.executemany(
            """INSERT INTO chunks
            (id, document_id, ordinal, text, page, section, sku, brand, metadata)
            VALUES (%(id)s, %(document_id)s, %(ordinal)s, %(text)s, %(page)s, %(section)s,
                    %(sku)s, %(brand)s, %(metadata)s)""",
            [{**asdict(chunk), "metadata": Jsonb(chunk.metadata)} for chunk in chunks],
        )


def list_chunks(document_id: str, limit: int = 100, offset: int = 0) -> list[dict]:
    with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """SELECT id, document_id, ordinal, text, page, section, sku, brand, metadata
            FROM chunks WHERE document_id = %s ORDER BY ordinal LIMIT %s OFFSET %s""",
            (document_id, limit, offset),
        )
        return cursor.fetchall()


# Embeddings are passed as pgvector text literals: no connection-specific Python adapter is needed.
def _vector_literal(values) -> str:
    from app.rag.embedder import validate_vector

    return "[" + ",".join(str(value) for value in validate_vector(values)) + "]"


def pending_embeddings(
    key: str, limit: int, document_id: str | None = None, after: str = ""
) -> list[dict]:
    with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """SELECT c.id, c.document_id, c.text FROM chunks c JOIN documents d ON d.id=c.document_id
            WHERE d.status='indexed' AND (c.embedding IS NULL OR c.embedding_key IS DISTINCT FROM %s)
              AND (%s::text IS NULL OR c.document_id=%s) AND c.id > %s
            ORDER BY c.id LIMIT %s""",
            (key, document_id, document_id, after, limit),
        )
        return cursor.fetchall()


def write_embeddings(rows: list[dict], vectors: list[list[float]], key: str) -> int:
    if len(rows) != len(vectors):
        raise ValueError("Each chunk needs exactly one vector")
    if not rows:
        return 0
    values = [
        (_vector_literal(vector), key, row["id"], row["text"]) for row, vector in zip(rows, vectors)
    ]
    with connection() as conn, conn.cursor() as cursor:
        cursor.executemany(
            """UPDATE chunks SET embedding=%s::vector, embedding_key=%s, embedded_at=now()
            WHERE id=%s AND text=%s""",
            values,
        )
        return cursor.rowcount


def _filter_sql(filters: dict | None):
    from psycopg import sql

    parts, params = [sql.SQL("d.status='indexed'")], []
    for field, value in (filters or {}).items():
        if value is None:
            continue
        if field == "document_ids":
            parts.append(sql.SQL("c.document_id=ANY(%s::text[])"))
        elif field in {"sku", "brand", "section"}:
            parts.append(sql.SQL("lower(c.{})=lower(%s)").format(sql.Identifier(field)))
        elif field == "page":
            parts.append(sql.SQL("c.page=%s"))
        else:
            raise ValueError(f"Unknown search filter: {field}")
        params.append(value)
    return sql.SQL(" AND ").join(parts), params


def _vector_pool(
    vector: list[float], key: str, candidates: int, minimum: float, filters: dict | None
):
    from psycopg import sql

    where, params = _filter_sql(filters)
    literal = _vector_literal(vector)
    query = sql.SQL("""
        SELECT id, 1-distance AS vector_score FROM (
            SELECT c.id, c.embedding <=> %s::vector AS distance
            FROM chunks c JOIN documents d ON d.id=c.document_id
            WHERE c.embedding IS NOT NULL AND c.embedding_key=%s AND {where}
            ORDER BY c.embedding <=> %s::vector LIMIT %s
        ) neighbors WHERE 1-distance >= %s
    """).format(where=where)
    return query, [literal, key, *params, literal, candidates, minimum]


def _keyword_pool(query: str, candidates: int, minimum: float, filters: dict | None):
    from psycopg import sql

    where, params = _filter_sql(filters)
    statement = sql.SQL("""
        SELECT id, lexical_score FROM (
            SELECT c.id, CASE WHEN lower(c.sku)=lower(%s) THEN 1.0::double precision
                ELSE ts_rank_cd(c.search_vector, q.value, 32)::double precision END AS lexical_score
            FROM chunks c JOIN documents d ON d.id=c.document_id CROSS JOIN (
                SELECT websearch_to_tsquery('pg_catalog.russian', %s) ||
                       plainto_tsquery('pg_catalog.simple', %s) AS value
            ) q
            WHERE {where} AND (c.search_vector @@ q.value OR lower(c.sku)=lower(%s))
        ) matches WHERE lexical_score >= %s ORDER BY lexical_score DESC, id LIMIT %s
    """).format(where=where)
    return statement, [query, query, query, *params, query, minimum, candidates]


_COLUMNS = "c.id AS chunk_id, c.document_id, c.text, c.page, c.section, c.sku, c.brand, c.metadata"


def search_vector(
    vector: list[float],
    key: str,
    *,
    limit: int = 10,
    candidates: int = 50,
    min_score: float = 0.0,
    filters: dict | None = None,
) -> list[dict]:
    from psycopg import sql

    pool, params = _vector_pool(vector, key, max(limit, candidates), min_score, filters)
    statement = sql.SQL("""WITH pool AS ({pool}) SELECT {columns}, pool.vector_score AS score
        FROM pool JOIN chunks c ON c.id=pool.id ORDER BY score DESC, c.id LIMIT %s""").format(
        pool=pool, columns=sql.SQL(_COLUMNS)
    )
    with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(statement, [*params, limit])
        return cursor.fetchall()


def search_keyword(
    query: str,
    *,
    limit: int = 10,
    candidates: int = 50,
    min_score: float = 0.0,
    filters: dict | None = None,
) -> list[dict]:
    from psycopg import sql

    pool, params = _keyword_pool(query, max(limit, candidates), min_score, filters)
    statement = sql.SQL("""WITH pool AS ({pool}) SELECT {columns}, pool.lexical_score AS score
        FROM pool JOIN chunks c ON c.id=pool.id ORDER BY score DESC, c.id LIMIT %s""").format(
        pool=pool, columns=sql.SQL(_COLUMNS)
    )
    with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(statement, [*params, limit])
        return cursor.fetchall()


def search_hybrid(
    query: str,
    vector: list[float],
    key: str,
    *,
    limit: int = 10,
    candidates: int = 50,
    min_similarity: float = 0.0,
    min_keyword_score: float = 0.0,
    min_score: float = 0.0,
    rrf_k: int = 60,
    filters: dict | None = None,
) -> list[dict]:
    from psycopg import sql

    if rrf_k < 1:
        raise ValueError("RRF k must be positive")
    vector_pool, vector_params = _vector_pool(
        vector, key, max(limit, candidates), min_similarity, filters
    )
    keyword_pool, keyword_params = _keyword_pool(
        query, max(limit, candidates), min_keyword_score, filters
    )
    statement = sql.SQL("""
        WITH vector_pool AS ({vector_pool}), keyword_pool AS ({keyword_pool}),
        vr AS (SELECT id, vector_score, row_number() OVER (ORDER BY vector_score DESC,id) AS rank FROM vector_pool),
        kr AS (SELECT id, lexical_score, row_number() OVER (ORDER BY lexical_score DESC,id) AS rank FROM keyword_pool),
        fused AS (
            SELECT id, sum(contribution)/(2.0::double precision/(%s+1)) AS score FROM (
                SELECT id, 1.0::double precision/(%s+rank) AS contribution FROM vr
                UNION ALL SELECT id, 1.0::double precision/(%s+rank) AS contribution FROM kr
            ) contributions GROUP BY id
        ) SELECT {columns}, fused.score, vr.vector_score, kr.lexical_score
          FROM fused JOIN chunks c ON c.id=fused.id LEFT JOIN vr ON vr.id=c.id LEFT JOIN kr ON kr.id=c.id
          WHERE fused.score >= %s ORDER BY fused.score DESC, kr.lexical_score DESC NULLS LAST, c.id LIMIT %s
    """).format(vector_pool=vector_pool, keyword_pool=keyword_pool, columns=sql.SQL(_COLUMNS))
    with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            statement, [*vector_params, *keyword_params, rrf_k, rrf_k, rrf_k, min_score, limit]
        )
        return cursor.fetchall()


def get_chunks_by_ids(ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    with connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            "SELECT id, document_id, text, page, section, sku, brand FROM chunks WHERE id=ANY(%s::text[])",
            (ids,),
        )
        return {row["id"]: row for row in cursor.fetchall()}
