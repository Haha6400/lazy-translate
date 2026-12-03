"""Runs against a real Postgres when TEST_DATABASE_URL is set. Use an empty test database."""
import os
import uuid

import pytest

from core import storage
from core.models import AppError, Segment

URL = os.environ.get("TEST_DATABASE_URL")


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")
def test_save_list_load_replace_delete():
    id = str(uuid.uuid4())
    segments = [Segment(0, 0, 1.5, "It's \"fine\"; $5", "Ổn mà"), Segment(1, 1.5, 90, "Bye")]
    try:
        storage.save(URL, id, "Cuộc họp", segments)
        assert storage.load(URL, id) == segments
        segments[1].vi = "Tạm biệt"
        storage.save(URL, id, "Cuộc họp 2", segments)
        assert storage.load(URL, id) == segments
        saved = [s for s in storage.list_saved(URL) if s.id == id]
        assert [(s.name, s.duration) for s in saved] == [("Cuộc họp 2", 90)]
    finally:
        storage.delete(URL, id)
    with pytest.raises(AppError, match="deleted"):
        storage.load(URL, id)


def test_connection_errors_hide_the_password():
    with pytest.raises(AppError) as error:
        storage.list_saved("postgresql://me:hunter2@127.0.0.1:1/db")
    assert "hunter2" not in str(error.value)
