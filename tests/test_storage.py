"""Runs against a real Postgres when TEST_DATABASE_URL is set. Use an empty test database."""
import os
import uuid

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from core import storage
from core.models import AppError, Segment

URL = os.environ.get("TEST_DATABASE_URL")
ME, OTHER = "test|me", "test|other"


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")
def test_save_list_load_replace_delete():
    id = str(uuid.uuid4())
    segments = [Segment(0, 0, 1.5, "It's \"fine\"; $5", "Ổn mà"), Segment(1, 1.5, 90, "Bye")]
    try:
        storage.save(URL, ME, id, "Cuộc họp", segments)
        assert storage.load(URL, ME, id) == segments
        segments[1].vi = "Tạm biệt"
        storage.save(URL, ME, id, "Cuộc họp 2", segments)
        assert storage.load(URL, ME, id) == segments
        saved = [s for s in storage.list_saved(URL, ME) if s.id == id]
        assert [(s.name, s.duration) for s in saved] == [("Cuộc họp 2", 90)]
    finally:
        storage.delete(URL, ME, id)
    with pytest.raises(AppError, match="deleted"):
        storage.load(URL, ME, id)


def test_connection_errors_hide_the_password():
    with pytest.raises(AppError) as error:
        storage.list_saved("postgresql://me:hunter2@127.0.0.1:1/db", ME)
    assert "hunter2" not in str(error.value)


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")
def test_accounts_cannot_touch_each_others_transcripts():
    id, mine = str(uuid.uuid4()), [Segment(0, 0, 1, "Mine", "Của tôi")]
    storage.save(URL, ME, id, "Mine", mine)
    try:
        assert id not in [s.id for s in storage.list_saved(URL, OTHER)]
        with pytest.raises(AppError):
            storage.load(URL, OTHER, id)
        with pytest.raises(AppError, match="another account"):
            storage.save(URL, OTHER, id, "Stolen", [Segment(0, 0, 1, "Stolen")])
        storage.delete(URL, OTHER, id)
        assert storage.load(URL, ME, id) == mine
    finally:
        storage.delete(URL, ME, id)


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")
def test_older_table_is_upgraded_and_keeps_its_rows():
    # In its own schema, so a real transcripts table is never touched.
    schema = f"test_{uuid.uuid4().hex}"
    url = make_conninfo(URL, options=f"-c search_path={schema}")
    try:
        with psycopg.connect(url) as c:
            c.execute(f"create schema {schema}")
            c.execute("""create table transcripts (id uuid primary key, name text not null,
                duration real not null, segments jsonb not null,
                created_at timestamptz not null default now())""")
            c.execute("insert into transcripts values (%s, 'Old', 1, '[]')", (str(uuid.uuid4()),))
        assert storage.list_saved(url, ME) == []
        with psycopg.connect(url) as c:
            assert c.execute("select name, user_id from transcripts").fetchall() == [("Old", None)]
    finally:
        with psycopg.connect(URL) as c:
            c.execute(f"drop schema if exists {schema} cascade")
