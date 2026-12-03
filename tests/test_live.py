import httpx
import pytest

from core import live
from core.languages import Pair
from core.models import AppError, Segment


def reply(monkeypatch, status=200, body=None, error=None):
    sent = {}

    def post(url, **kwargs):
        sent.update(kwargs, url=url)
        if error:
            raise error
        return httpx.Response(status, json=body or {}, request=httpx.Request("POST", url))
    monkeypatch.setattr(live.httpx, "post", post)
    return sent


def test_browser_gets_a_locked_token_but_not_the_key(monkeypatch):
    sent = reply(monkeypatch, body={"name": "auth_tokens/abc"})
    session = live.create_session("secret-key", Pair("ja", "vi"), "latent space")
    assert session["token"] == "auth_tokens/abc"
    assert "secret-key" not in str(session) and "secret-key" not in sent["url"]
    assert sent["json"]["bidiGenerateContentSetup"] == session["setup"]
    assert "latent space" in str(session["setup"]["systemInstruction"])
    assert session["setup"]["generationConfig"]["translationConfig"]["targetLanguageCode"] == "vi"


@pytest.mark.parametrize("status, message", [
    (429, "usage limit"), (403, "GEMINI_API_KEY"), (500, "couldn't start"), (200, "couldn't start")])
def test_token_errors_are_readable(monkeypatch, status, message):
    reply(monkeypatch, status)
    with pytest.raises(AppError, match=message):
        live.create_session("key", Pair())


def test_network_error_is_readable(monkeypatch):
    reply(monkeypatch, error=httpx.ConnectError("boom"))
    with pytest.raises(AppError, match="reach Gemini"):
        live.create_session("key", Pair())


def test_rows_from_the_browser_are_checked():
    rows = [
        {"start": 1, "end": 2.5, "text": " Hi\x00. ", "translation": "Chào."},
        {"start": 5, "end": 3, "text": "", "translation": "Tạm biệt."},
        {"start": float("nan"), "end": "x", "text": "Odd", "translation": None},
        {"text": " ", "translation": ""}, "junk", None,
    ]
    assert live.to_segments(rows) == [
        Segment(0, 1, 2.5, "Hi.", "Chào."), Segment(1, 5, 5, "[unclear]", "Tạm biệt."),
        Segment(2, 0, 0, "Odd", "")]
    assert live.to_segments(None) == live.to_segments({"a": 1}) == []
