"""Page tests with the backend faked, so no Groq calls are made."""
import io
from datetime import UTC, datetime
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import core.audio
import core.storage
import core.transcribe
import core.translate
from core.models import AppError, Chunk, Segment

APP = str(Path(__file__).parent.parent / "app.py")


class Upload(io.BytesIO):
    def __init__(self, data, file_id="file-1", name="talk.m4a"):
        super().__init__(data)
        self.file_id, self.name = file_id, name


@pytest.fixture
def page(monkeypatch):
    calls = {"transcribe": 0, "translate": 0}

    def transcribe(client, chunk, terms, on_wait):
        calls["transcribe"] += 1
        if calls["transcribe"] == calls.get("fail_transcribe"):
            raise AppError("Network problem.")
        return [Segment(0, chunk.offset, chunk.offset + 1, f"It costs $5 at {chunk.offset}.")]

    def translate(client, segments, terms, on_wait):
        calls["translate"] += 1
        segments[0].vi = "Xin chào"
        yield
        if calls["translate"] == calls.get("fail_translate"):
            raise AppError("Groq's usage limit is reached.")
        for s in segments:
            s.vi = s.vi or "Tạm biệt"
        yield

    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: Upload(b"audio"))
    monkeypatch.setattr(st, "audio_input",
                        lambda *a, **k: Upload(b"voice", "file-2", "audio.wav"))
    monkeypatch.setattr(st, "audio", lambda *a, **k: None)
    monkeypatch.setattr(core.audio, "prepare",
                        lambda source, workdir: [Chunk(source, 0.0), Chunk(source, 600.0)])
    monkeypatch.setattr(core.transcribe, "transcribe", transcribe)
    monkeypatch.setattr(core.translate, "translate", translate)
    at = AppTest.from_file(APP, default_timeout=20)
    at.secrets["GROQ_API_KEY"] = "test"
    at.calls = calls
    return at.run()


def start_button(page):
    return next(b for b in page.button
                if b.label in ("Transcribe and translate", "Continue", "Retry translation"))


def has_results(page):
    return "Side by side" in [t.label for t in page.tabs]


def labels(page):
    return [b.label for b in page.button]


def test_full_flow_and_no_repeat_calls(page):
    start_button(page).click().run()
    assert not page.exception and not page.error
    assert has_results(page)
    assert "Transcribe and translate" not in labels(page)
    page.run()
    assert page.calls == {"transcribe": 2, "translate": 1}


def test_retry_translation_keeps_the_transcript(page):
    page.calls["fail_translate"] = 1
    start_button(page).click().run()
    assert "usage limit" in page.error[0].value
    assert has_results(page)  # finished results stay visible
    assert start_button(page).label == "Retry translation" and not start_button(page).disabled
    start_button(page).click().run()
    assert not page.error
    assert page.calls["transcribe"] == 2


def test_continue_skips_finished_parts(page):
    page.calls["fail_transcribe"] = 2
    start_button(page).click().run()
    assert page.error[0].value == "Network problem."
    assert start_button(page).label == "Continue"
    start_button(page).click().run()
    assert not page.error and has_results(page)
    assert page.calls["transcribe"] == 3  # part 1 once, part 2 twice


def test_recording_and_upload_keep_separate_results(page):
    start_button(page).click().run()
    assert page.calls["transcribe"] == 2

    page.session_state["source"] = "record"
    page.run()
    assert not has_results(page)
    start_button(page).click().run()
    assert not page.exception and not page.error and has_results(page)
    assert page.calls["transcribe"] == 4

    page.session_state["source"] = "upload"
    page.run()
    assert has_results(page)
    assert page.calls["transcribe"] == 4


@pytest.fixture
def database(page, monkeypatch):
    rows = {}

    def save(url, id, name, segments):
        if rows.pop("broken", None):
            raise AppError("Can't reach the database.")
        rows[id] = (name, list(segments))

    monkeypatch.setattr(core.storage, "save", save)
    monkeypatch.setattr(core.storage, "load", lambda url, id: rows[id][1])
    monkeypatch.setattr(core.storage, "delete", lambda url, id: rows.pop(id))
    monkeypatch.setattr(core.storage, "list_saved", lambda url: [
        core.storage.Saved(id, name, 60, datetime(2026, 12, 3, tzinfo=UTC))
        for id, (name, _) in rows.items()])
    page.secrets["DATABASE_URL"] = "test"
    return rows


def test_nothing_is_saved_until_asked(page, database):
    start_button(page).click().run()
    assert has_results(page) and not database

    page.button("save").click().run()
    assert not page.exception
    assert [name for name, _ in database.values()] == ["talk"]
    assert "Save" not in labels(page)
    assert "Open" in labels(page)


def test_failed_save_can_be_retried(page, database):
    start_button(page).click().run()
    database["broken"] = True
    page.button("save").click().run()
    assert "database" in page.error[0].value and has_results(page)
    page.button("save").click().run()
    assert not page.error and len(database) == 1


def test_no_save_without_a_database(page):
    start_button(page).click().run()
    assert has_results(page) and "Save" not in labels(page)
