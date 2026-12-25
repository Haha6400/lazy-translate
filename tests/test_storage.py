"""Runs against a real Postgres when TEST_DATABASE_URL is set. Use an empty test database."""
import os
import uuid

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from core import storage
from core.languages import CONVERSATION, Pair
from core.models import AppError, Segment

URL = os.environ.get("TEST_DATABASE_URL")
ME, OTHER = "test|me", "test|other"


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")
def test_save_list_load_replace_delete():
    id = str(uuid.uuid4())
    segments = [Segment(0, 0, 1.5, "It's \"fine\"; $5", "Ổn mà"), Segment(1, 1.5, 90, "Bye", swapped=True)]
    try:
        storage.save(URL, ME, id, "Cuộc họp", segments, Pair())
        assert storage.load(URL, ME, id) == segments
        segments[1].translation = "Tạm biệt"
        storage.save(URL, ME, id, "Cuộc họp 2", segments, CONVERSATION)
        assert storage.load(URL, ME, id) == segments
        saved = [s for s in storage.list_saved(URL, ME) if s.id == id]
        assert [(s.name, s.duration, s.pair) for s in saved] == [("Cuộc họp 2", 90, CONVERSATION)]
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
    storage.save(URL, ME, id, "Mine", mine, Pair())
    try:
        assert id not in [s.id for s in storage.list_saved(URL, OTHER)]
        with pytest.raises(AppError):
            storage.load(URL, OTHER, id)
        with pytest.raises(AppError, match="another account"):
            storage.save(URL, OTHER, id, "Stolen", [Segment(0, 0, 1, "Stolen")], Pair())
        storage.delete(URL, OTHER, id)
        assert storage.load(URL, ME, id) == mine
    finally:
        storage.delete(URL, ME, id)


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")
def test_older_table_is_upgraded_and_keeps_its_rows():
    # In its own schema, so a real transcripts table is never touched.
    schema = f"test_{uuid.uuid4().hex}"
    old = str(uuid.uuid4())
    url = make_conninfo(URL, options=f"-c search_path={schema}")
    try:
        with psycopg.connect(url) as c:
            c.execute(f"create schema {schema}")
            c.execute("""create table transcripts (id uuid primary key, name text not null,
                duration real not null, segments jsonb not null,
                created_at timestamptz not null default now())""")
            c.execute("insert into transcripts values (%s, 'Old', 1, %s)",
                      (old, '[{"id": 0, "start": 0, "end": 1, "en": "Hi", "vi": "Chào"}]'))
        assert storage.list_saved(url, ME) == []
        with psycopg.connect(url) as c:
            assert c.execute("select name, user_id from transcripts").fetchall() == [("Old", None)]
            c.execute("update transcripts set user_id = %s", (ME,))
        assert storage.list_saved(url, ME)[0].pair == Pair("en", "vi")
        assert storage.load(url, ME, old) == [Segment(0, 0, 1, "Hi", "Chào")]
    finally:
        with psycopg.connect(URL) as c:
            c.execute(f"drop schema if exists {schema} cascade")
