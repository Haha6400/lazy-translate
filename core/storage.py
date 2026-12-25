"""Saved transcripts, in a Postgres database."""
from dataclasses import asdict, dataclass
from datetime import datetime

import psycopg
from psycopg.types.json import Jsonb

from core.languages import Pair
from core.models import AppError, Segment

# Each statement is safe to repeat. Rows saved before sign-in existed have no user_id,
# so nobody can see them until they are given an owner.
SCHEMA = """
create table if not exists transcripts (
    id uuid primary key,
    name text not null,
    duration real not null,
    segments jsonb not null,
    created_at timestamptz not null default now()
);
alter table transcripts add column if not exists user_id text;
alter table transcripts add column if not exists spoken text not null default 'en';
alter table transcripts add column if not exists target text not null default 'vi';
alter table transcripts add column if not exists both_spoken boolean not null default false;
create index if not exists transcripts_by_user on transcripts (user_id, created_at desc);
"""
_ready: set[str] = set()  # databases whose schema is set up


@dataclass
class Saved:
    id: str
    name: str
    duration: float
    created_at: datetime
    pair: Pair


def save(url: str, user_id: str, id: str, name: str, segments: list[Segment],
         pair: Pair) -> None:
    """Save a transcript. Saving the same id again replaces it, so retrying is safe."""
    rows = _run(url, """
        insert into transcripts (id, user_id, name, duration, segments, spoken, target, both_spoken)
        values (%s, %s, %s, %s, %s, %s, %s, %s)
        on conflict (id) do update
        set name = excluded.name, duration = excluded.duration, segments = excluded.segments,
            spoken = excluded.spoken, target = excluded.target, both_spoken = excluded.both_spoken
        where transcripts.user_id = excluded.user_id
        returning id
    """, (id, user_id, name, segments[-1].end, Jsonb([asdict(s) for s in segments]),
          pair.spoken, pair.target, pair.both))
    if not rows:
        raise AppError("This transcript belongs to another account.")


def list_saved(url: str, user_id: str) -> list[Saved]:
    rows = _run(url, """
        select id::text, name, duration, created_at, spoken, target, both_spoken from transcripts
        where user_id = %s order by created_at desc
    """, (user_id,))
    return [Saved(*row[:4], Pair(*row[4:])) for row in rows]


def load(url: str, user_id: str, id: str) -> list[Segment]:
    rows = _run(url, "select segments from transcripts where id = %s and user_id = %s", (id, user_id))
    if not rows:
        raise AppError("This transcript has already been deleted.")
    # Transcripts saved before Japanese was added use "en" and "vi" as names.
    return [Segment(s["id"], s["start"], s["end"], s.get("text", s.get("en", "")),
                    s.get("translation", s.get("vi", "")), s.get("swapped", False)) for s in rows[0][0]]


def delete(url: str, user_id: str, id: str) -> None:
    _run(url, "delete from transcripts where id = %s and user_id = %s", (id, user_id))


def _run(url: str, query: str, values: tuple) -> list[tuple]:
    try:
        # prepare_threshold=None: prepared statements can fail on pooled connections
        with psycopg.connect(url, connect_timeout=15, prepare_threshold=None) as connection:
            if url not in _ready:
                connection.execute(SCHEMA)
                connection.commit()
                _ready.add(url)
            cursor = connection.execute(query, values)
            return cursor.fetchall() if cursor.description else []
    except psycopg.Error:  # the original message can contain connection details
        raise AppError("Can't reach the database. Check DATABASE_URL, or try again in a minute.") from None
