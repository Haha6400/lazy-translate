"""Page tests with the backend faked, so no Groq calls are made."""
import io
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import core.audio
import core.transcribe
import core.translate
from core.models import AppError, Chunk, Segment

APP = str(Path(__file__).parent.parent / "app.py")


class Upload(io.BytesIO):
    file_id, name = "file-1", "talk.m4a"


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
    monkeypatch.setattr(st, "audio", lambda *a, **k: None)
    monkeypatch.setattr(core.audio, "prepare",
                        lambda source, workdir: [Chunk(source, 0.0), Chunk(source, 600.0)])
    monkeypatch.setattr(core.transcribe, "transcribe", transcribe)
    monkeypatch.setattr(core.translate, "translate", translate)
    at = AppTest.from_file(APP, default_timeout=20)
    at.secrets["GROQ_API_KEY"] = "test"
    at.calls = calls
    return at.run()


def labels(page):
    return [b.label for b in page.button]


def test_full_flow_and_no_repeat_calls(page):
    page.button[0].click().run()
    assert not page.exception and not page.error
    assert [t.label for t in page.tabs] == ["Side by side", "English", "Vietnamese"]
    assert "Transcribe and translate" not in labels(page)
    page.run()
    assert page.calls == {"transcribe": 2, "translate": 1}


def test_retry_translation_keeps_the_transcript(page):
    page.calls["fail_translate"] = 1
    page.button[0].click().run()
    assert "usage limit" in page.error[0].value
    assert page.tabs  # finished results stay visible
    assert page.button[0].label == "Retry translation" and not page.button[0].disabled
    page.button[0].click().run()
    assert not page.error
    assert page.calls["transcribe"] == 2


def test_continue_skips_finished_parts(page):
    page.calls["fail_transcribe"] = 2
    page.button[0].click().run()
    assert page.error[0].value == "Network problem."
    assert page.button[0].label == "Continue"
    page.button[0].click().run()
    assert not page.error and page.tabs
    assert page.calls["transcribe"] == 3  # part 1 once, part 2 twice
