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
from core.languages import CONVERSATION, Pair
from core.models import AppError, Chunk, Segment

APP = str(Path(__file__).parent.parent / "app.py")


class Upload(io.BytesIO):
    def __init__(self, data, file_id="file-1", name="talk.m4a"):
        super().__init__(data)
        self.file_id, self.name = file_id, name


@pytest.fixture
def page(monkeypatch):
    calls = {"transcribe": 0, "translate": 0}

    def transcribe(client, chunk, spoken, on_wait):
        calls["spoken"] = spoken
        calls["transcribe"] += 1
        if calls["transcribe"] == calls.get("fail_transcribe"):
            raise AppError("Network problem.")
        return [Segment(0, chunk.offset, chunk.offset + 1, f"It costs $5 at {chunk.offset}.")]

    def translate(client, segments, pair, on_wait):
        calls["pair"] = pair
        calls["translate"] += 1
        segments[0].translation = "Xin chào"
        yield
        if calls["translate"] == calls.get("fail_translate"):
            raise AppError("Groq's usage limit is reached.")
        for s in segments:
            s.translation = s.translation or "Tạm biệt"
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
                if b.label in ("Transcribe and translate", "Translate", "Continue", "Retry translation"))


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
    assert (page.calls["transcribe"], page.calls["translate"]) == (2, 1)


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


class User(dict):
    @property
    def is_logged_in(self):
        return bool(self)


ME = User(iss="https://accounts.google.com", sub="123", email="Me@example.com", email_verified=True)


def sign_in(page, monkeypatch, user=ME):
    page.secrets["auth"] = {"client_id": "test"}
    monkeypatch.setattr(st, "user", user)


@pytest.fixture
def database(page, monkeypatch):
    rows, rows_by_user = {}, {}

    def save(url, user, id, name, segments, pair):
        if rows.pop("broken", None):
            raise AppError("Can't reach the database.")
        rows[id] = (name, list(segments), pair)
        rows_by_user.setdefault(user, []).append(id)

    monkeypatch.setattr(core.storage, "save", save)
    monkeypatch.setattr(core.storage, "load", lambda url, user, id: rows[id][1])
    monkeypatch.setattr(core.storage, "delete", lambda url, user, id: rows.pop(id))
    monkeypatch.setattr(core.storage, "list_saved", lambda url, user: [
        core.storage.Saved(id, name, 60, datetime(2026, 12, 3, tzinfo=UTC), pair)
        for id, (name, _, pair) in rows.items() if id in rows_by_user.get(user, [])])
    page.secrets["DATABASE_URL"] = "test"
    sign_in(page, monkeypatch)
    page.run()
    page.by_user = rows_by_user
    return rows


def test_nothing_is_saved_until_asked(page, database):
    start_button(page).click().run()
    assert has_results(page) and not database

    page.button("save").click().run()
    assert not page.exception
    assert [name for name, *_ in database.values()] == ["talk"]
    assert list(page.by_user) == ["https://accounts.google.com|123"]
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


def test_sign_in_comes_first(page, monkeypatch):
    sign_in(page, monkeypatch, User())
    page.run()
    assert not page.exception and labels(page) == ["Sign in with Google"]


@pytest.mark.parametrize("allowed, user, ok", [
    (["me@example.com"], ME, True),
    ("other@example.com, me@example.com", ME, True),
    (["other@example.com"], ME, False),
    (["me@example.com"], User(ME, email_verified=False), False),
])
@pytest.mark.parametrize("below_auth", [False, True])
def test_allowed_emails(page, monkeypatch, allowed, user, ok, below_auth):
    sign_in(page, monkeypatch, user)
    if below_auth:
        page.secrets["auth"] = {"client_id": "test", "ALLOWED_EMAILS": allowed}
    else:
        page.secrets["ALLOWED_EMAILS"] = allowed
    page.run()
    assert not page.exception
    assert ("Transcribe and translate" in labels(page)) == ok
    assert bool(page.error) != ok
    assert "Sign out" in labels(page)


def test_live_needs_a_key(page):
    page.button("pick_live").click().run()
    assert not page.exception and not has_results(page)
    assert any("GEMINI_API_KEY" in c.value for c in page.caption)


def test_finished_live_session_can_be_saved(page, database):
    page.secrets["GEMINI_API_KEY"] = "test"
    page.button("pick_live").click().run()
    assert not page.exception and not has_results(page)

    page.session_state["live_active"] = True
    page.run()
    assert all(page.button(k).disabled for k in ("pick_upload", "pick_record", "sign_out"))

    from types import SimpleNamespace
    page.session_state["live_active"] = False
    page.session_state["live_job"] = SimpleNamespace(
        segments=[Segment(0, 0, 1, "Hi.", "Chào.")], done=True, untranslated=0, error="", id="live-1",
        saved=None, saved_name="", save_error="", chunks={}, transcript=[], pair=Pair("ja", "en"))
    page.run()
    assert not page.exception and has_results(page)
    page.button("save").click().run()
    assert [name for name, *_ in database.values()] == ["Live session"]


def test_conversation_is_only_for_real_time(page, database):
    from types import SimpleNamespace
    page.secrets["GEMINI_API_KEY"] = "test"
    spoken = lambda: page.segmented_control("spoken") if hasattr(page, "segmented_control") else page.button_group("spoken")
    assert len(spoken().options) == 3
    page.button("pick_live").click().run()
    spoken().set_value("both").run()
    assert not page.exception and page.session_state["live_pair"] == CONVERSATION

    page.session_state["live_job"] = SimpleNamespace(
        segments=[Segment(0, 0, 1, "Chào.", "こんにちは。"), Segment(1, 2, 3, "Vâng.", "はい。", True)],
        done=True, untranslated=0, error="", id="live-1",
        saved=None, saved_name="", save_error="", chunks={}, transcript=[], pair=CONVERSATION)
    page.run()
    assert not page.exception and [t.label for t in page.tabs] == ["Side by side", "Vietnamese", "Japanese"]
    page.button("save").click().run()
    assert [pair for *_, pair in database.values()] == [CONVERSATION]

    page.button("pick_upload").click().run()
    assert not page.exception and page.session_state["spoken"] == "vi"


def test_discard_removes_the_result_without_saving(page, database):
    start_button(page).click().run()
    page.button("discard").click().run()
    assert not page.exception and not has_results(page) and not database
    assert start_button(page).label == "Transcribe and translate"  # the file is still there


def test_discard_live_result(page, database):
    from types import SimpleNamespace
    page.secrets["GEMINI_API_KEY"] = "test"
    page.button("pick_live").click().run()
    page.session_state["live_job"] = SimpleNamespace(
        segments=[Segment(0, 0, 1, "Hi.", "Chào.")], done=True, untranslated=0, error="", id="live-1",
        saved=None, saved_name="", save_error="", chunks={}, transcript=[], pair=Pair("ja", "en"))
    page.run()
    page.button("discard").click().run()
    assert not page.exception and not has_results(page) and not database


def test_japanese_can_be_translated_twice_but_transcribed_once(page, database):
    page.session_state["spoken"] = "ja"
    page.run()
    start_button(page).click().run()
    assert not page.exception and has_results(page)
    assert page.calls["spoken"] == "ja" and page.calls["pair"] == Pair("ja", "vi")
    assert "Japanese" in [t.label for t in page.tabs]

    page.session_state["target-ja"] = "en"
    page.run()
    assert not has_results(page) and start_button(page).label == "Translate"
    start_button(page).click().run()
    assert page.calls["pair"] == Pair("ja", "en")
    assert page.calls["transcribe"] == 2  # two parts, once each
    page.button("save").click().run()
    assert [pair for *_, pair in database.values()] == [Pair("ja", "en")]

    page.session_state["target-ja"] = "vi"
    page.run()
    assert has_results(page)  # the first translation is still there


def test_saved_list_from_before_an_update_is_reloaded(page, database):
    # An open page keeps its session when the app is updated, so it can hold objects of the old class.
    from types import SimpleNamespace
    page.session_state["history"] = [SimpleNamespace(
        id="old", name="Old", duration=60, created_at=datetime(2026, 12, 3, tzinfo=UTC))]
    page.run()
    assert not page.exception
    assert page.session_state["history"] == []


def test_recording_starts_by_itself_but_upload_waits(page):
    page.session_state["auto_start"] = True  # set by the recorder when it stops
    page.run()
    assert page.calls["transcribe"] == 0  # the upload tab is open

    page.session_state["source"] = "record"
    page.session_state["auto_start"] = True
    page.run()
    assert not page.exception and has_results(page)
    assert page.calls["transcribe"] == 2
    page.run()
    assert page.calls["transcribe"] == 2


def test_open_tab_is_marked_and_named(page):
    for source, title in (("record", "Record"), ("live", "Real-time translation"), ("upload", "Upload a file")):
        page.button(f"pick_{source}").click().run()
        assert not page.exception
        marked = [b.label for b in page.button if b.key.startswith("pick_") and b.proto.type == "primary"]
        assert marked == [title]
