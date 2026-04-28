from __future__ import annotations

import re
from typing import Iterable


def validate_table_name(name: str) -> str:
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$", name):
        raise ValueError(f"Некорректное имя таблицы: {name}")
    return name


def vector_literal(vec: Iterable[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def connect_pg(dsn: str):
    try:
        import psycopg2
        from psycopg2.extras import execute_values
    except ImportError as exc:
        raise ImportError("Нужен psycopg2 для записи в Postgres.") from exc
    conn = psycopg2.connect(dsn)
    return conn, execute_values


def init_db(conn, table: str, dim: int, feature_dim: int | None = None) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {table} (
                party_rk TEXT NOT NULL,
                embedding VECTOR({dim}) NOT NULL,
                tag_vector TEXT[],
                llm_text TEXT,
                PRIMARY KEY (party_rk)
            );
        """)
        cur.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS tag_vector TEXT[];")
        cur.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS llm_text TEXT;")
        cur.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS recon_error;")
        if feature_dim is not None:
            cur.execute(
                f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS feature_vector VECTOR({feature_dim});"
            )
    conn.commit()


def ensure_feature_vector_column(conn, table: str, feature_dim: int) -> None:
    with conn.cursor() as cur:
        cur.execute(
            f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS feature_vector VECTOR({feature_dim});"
        )
    conn.commit()


def insert_embeddings(
    conn,
    execute_values,
    table: str,
    rows: list[tuple],
    upsert: bool,
    *,
    with_feature_vector: bool = False,
) -> None:
    if with_feature_vector:
        cols = "party_rk, embedding, tag_vector, llm_text, feature_vector"
        template = "(%s, %s::vector, %s::text[], %s, %s::vector)"
        conflict_set = (
            "SET embedding = EXCLUDED.embedding, "
            "tag_vector = EXCLUDED.tag_vector, llm_text = EXCLUDED.llm_text, "
            "feature_vector = EXCLUDED.feature_vector"
        )
    else:
        cols = "party_rk, embedding, tag_vector, llm_text"
        template = "(%s, %s::vector, %s::text[], %s)"
        conflict_set = (
            "SET embedding = EXCLUDED.embedding, "
            "tag_vector = EXCLUDED.tag_vector, llm_text = EXCLUDED.llm_text"
        )
    conflict = ""
    if upsert:
        conflict = f" ON CONFLICT (party_rk) DO UPDATE {conflict_set}"
    sql = f"INSERT INTO {table} ({cols}) VALUES %s{conflict}"
    with conn.cursor() as cur:
        execute_values(
            cur,
            sql,
            rows,
            template=template,
            page_size=1000,
        )
    conn.commit()
