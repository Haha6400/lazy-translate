"""Saved transcripts, in a Postgres database."""
from dataclasses import asdict, dataclass
from datetime import datetime

import psycopg
from psycopg.types.json import Jsonb

from core.models import AppError, Segment

SCHEMA = """
create table if not exists transcripts (
    id uuid primary key,
    name text not null,
    duration real not null,
    segments jsonb not null,
    created_at timestamptz not null default now()
)
"""


@dataclass
class Saved:
    id: str
    name: str
    duration: float
    created_at: datetime


def save(url: str, id: str, name: str, segments: list[Segment]) -> None:
    """Save a transcript. Saving the same id again replaces it, so retrying is safe."""
    _run(url, """
        insert into transcripts (id, name, duration, segments) values (%s, %s, %s, %s)
        on conflict (id) do update
        set name = excluded.name, duration = excluded.duration, segments = excluded.segments
    """, (id, name, segments[-1].end, Jsonb([asdict(s) for s in segments])))


def list_saved(url: str) -> list[Saved]:
    rows = _run(url, """
        select id::text, name, duration, created_at from transcripts order by created_at desc
    """)
    return [Saved(*row) for row in rows]


def load(url: str, id: str) -> list[Segment]:
    rows = _run(url, "select segments from transcripts where id = %s", (id,))
    if not rows:
        raise AppError("This transcript has already been deleted.")
    return [Segment(**s) for s in rows[0][0]]


def delete(url: str, id: str) -> None:
    _run(url, "delete from transcripts where id = %s", (id,))


def _run(url: str, query: str, values: tuple = ()) -> list[tuple]:
    try:
        # prepare_threshold=None: prepared statements can fail on pooled connections
        with psycopg.connect(url, connect_timeout=15, prepare_threshold=None) as connection:
            connection.execute(SCHEMA)
            cursor = connection.execute(query, values)
            return cursor.fetchall() if cursor.description else []
    except psycopg.Error:  # the original message can contain connection details
        raise AppError("Can't reach the database. Check DATABASE_URL, or try again in a minute.") from None
