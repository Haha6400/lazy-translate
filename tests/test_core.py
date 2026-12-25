import json
import subprocess
import unicodedata
from types import SimpleNamespace

import httpx
import pytest
from groq import APIConnectionError, AuthenticationError, BadRequestError, RateLimitError

from core import audio, groq_api
from core.export import to_srt, to_txt
from core.languages import CONVERSATION, Pair
from core.models import AppError, Chunk, Segment
from core.transcribe import join_sentences, transcribe
from core.translate import is_valid, make_prompt, translate


def api_error(kind, status, headers=None, message="error"):
    request = httpx.Request("POST", "https://example.test")
    return kind(message, response=httpx.Response(status, headers=headers, request=request), body=None)


@pytest.fixture
def sleeps(monkeypatch):
    waits = []
    monkeypatch.setattr(groq_api.time, "sleep", waits.append)
    return waits


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


# --- audio ---

def test_cuts_at_last_silence_or_at_the_limit():
    assert audio.cut_points(500, []) == []
    assert audio.cut_points(1300, [(300, 302), (550, 552), (700, 702)]) == [551, 701]
    assert audio.cut_points(700, []) == [600]


def test_parse_silences_including_unfinished_one():
    log = "silence_start: -0.01\nsilence_end: 1.5 | silence_duration: 1.5\nsilence_start: 8"
    assert audio.parse_silences(log, 10) == [(0.0, 1.5), (8.0, 10)]


def test_prepare_splits_without_losing_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "CHUNK_SECONDS", 10)
    monkeypatch.setattr(audio, "MIN_CHUNK_SECONDS", 1)
    source = tmp_path / "in.m4a"
    # tone with a silent gap from 7 to 8 seconds
    ffmpeg("-f", "lavfi", "-i", "sine=duration=15", "-af", "volume=0:enable='between(t,7,8)'", source)
    chunks = audio.prepare(source, tmp_path)
    assert [c.offset for c in chunks] == [0.0, pytest.approx(7.5, abs=0.2)]
    assert sum(audio._duration(c.path) for c in chunks) == pytest.approx(15, abs=0.2)


def test_prepare_rejects_bad_files(tmp_path, monkeypatch):
    corrupt = tmp_path / "corrupt.m4a"
    corrupt.write_bytes(b"not audio" * 100)
    with pytest.raises(AppError, match="can't be read"):
        audio.prepare(corrupt, tmp_path)

    silent = tmp_path / "silent.m4a"
    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", 5, silent)
    with pytest.raises(AppError, match="silent"):
        audio.prepare(silent, tmp_path)

    monkeypatch.setattr(audio, "MAX_DURATION", 3)
    with pytest.raises(AppError, match="2 hours"):
        audio.prepare(silent, tmp_path)


# --- Groq calls ---

def failing_then_ok(*errors):
    queue = list(errors)

    def request():
        if queue:
            raise queue.pop(0)
        return "ok"
    return request


def test_rate_limit_waits_as_told(sleeps):
    errors = [api_error(RateLimitError, 429, {"retry-after": "7"}) for _ in range(6)]
    assert groq_api.call(failing_then_ok(*errors)) == "ok"
    assert sleeps == [8] * 6


def test_endless_rate_limit_stops(sleeps):
    errors = [api_error(RateLimitError, 429, {"retry-after": "59"}) for _ in range(9)]
    with pytest.raises(AppError, match="usage limit"):
        groq_api.call(failing_then_ok(*errors))
    assert sum(sleeps) <= groq_api.MAX_TOTAL_WAIT


def test_network_errors_are_retried_three_times(sleeps):
    error = APIConnectionError(request=httpx.Request("POST", "https://example.test"))
    assert groq_api.call(failing_then_ok(*[error] * 3)) == "ok"
    with pytest.raises(AppError, match="reach Groq"):
        groq_api.call(failing_then_ok(*[error] * 4))


def test_long_rate_limit_stops(sleeps):
    with pytest.raises(AppError, match="11 min"):
        groq_api.call(failing_then_ok(api_error(RateLimitError, 429, {"retry-after": "600"})))
    assert sleeps == []


def test_bad_key_is_not_retried(sleeps):
    with pytest.raises(AppError, match="API key"):
        groq_api.call(failing_then_ok(api_error(AuthenticationError, 401)))
    assert sleeps == []


# --- transcription ---

def test_transcribe_adds_chunk_offset(tmp_path):
    path = tmp_path / "a.flac"
    path.write_bytes(b"x")
    result = SimpleNamespace(segments=[{"start": 1, "end": 2, "text": " Hi. "},
                                       {"start": 2, "end": 3, "text": " "}])
    client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(
        create=lambda **kwargs: result)))
    assert transcribe(client, Chunk(path, 600)) == [Segment(0, 601, 602, "Hi.")]


def test_join_sentences():
    joined = join_sentences([
        Segment(0, 0, 1, "I went"), Segment(1, 1, 2, "home."),
        Segment(0, 2, 3, "Then"), Segment(1, 9, 10, "nothing"),  # long pause
    ])
    assert joined == [Segment(0, 0, 2, "I went home."), Segment(1, 2, 3, "Then"),
                      Segment(2, 9, 10, "nothing")]


# --- translation ---

class FakeChat:
    """Replies come from functions of the requested {id: English} segments."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.chat = SimpleNamespace(completions=self)

    def create(self, messages, **kwargs):
        wanted = json.loads(messages[1]["content"])["segments"]
        self.requests.append(wanted)
        items = self.replies.pop(0)(wanted)
        content = json.dumps({"items": items})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def good(wanted):
    return [{"id": int(i), "source": en, "translation": f"vi-{i}"} for i, en in wanted.items()]


def lines():
    return [Segment(0, 0, 1, "Good morning."), Segment(1, 1, 2, "Please sit down."),
            Segment(2, 2, 3, "Thank you.")]


def test_shifted_and_missing_lines_are_retried():
    def shifted(wanted):
        return [{"id": 0, "source": "Good morning.", "translation": "vi-0"},
                {"id": 1, "source": "Thank you.", "translation": "wrong"}]
    client, segments = FakeChat(shifted, good), lines()
    list(translate(client, segments))
    assert [s.translation for s in segments] == ["vi-0", "vi-1", "vi-2"]
    assert list(client.requests[1]) == ["1", "2"]


def test_invalid_json_is_retried_then_left_untranslated():
    def broken(wanted):
        raise api_error(BadRequestError, 400, message="json_validate_failed")
    client, segments = FakeChat(broken, broken, broken), lines()
    list(translate(client, segments))
    assert [s.translation for s in segments] == ["", "", ""]


def test_translate_continues_where_it_stopped():
    client, segments = FakeChat(good), lines()
    segments[0].translation = "done"
    list(translate(client, segments))
    assert [s.translation for s in segments] == ["done", "vi-1", "vi-2"]
    assert list(client.requests[0]) == ["1", "2"]


def test_shortened_translation_is_rejected():
    source = "Today I want to talk about my new research topic."
    assert not is_valid({"source": source, "translation": "Hôm nay tôi"}, source)
    assert is_valid({"source": source, "translation": "Hôm nay tôi muốn nói về đề tài nghiên cứu mới."}, source)


# --- export ---

def test_txt():
    segments = [Segment(0, 5, 6, "Hello", "Xin chào"), Segment(1, 3725, 3726, "Bye")]
    assert to_txt(segments, ("text", "translation")) == (
        "[00:05] Hello\nXin chào\n\n[1:02:05] Bye\n[not translated]\n")


def test_srt():
    assert to_srt([Segment(0, 3661.5, 3662.25, "Hi", "Chào")], "translation") == (
        "1\n01:01:01,500 --> 01:01:02,250\nChào\n")


def test_srt_splits_long_segments():
    srt = to_srt([Segment(0, 0, 30, "word " * 60)], "text")
    blocks = srt.strip().split("\n\n")
    assert len(blocks) > 1
    assert all(len(line) <= 42 for b in blocks for line in b.split("\n")[2:])
    assert blocks[0].split("\n")[1].startswith("00:00:00,000")
    assert blocks[-1].split("\n")[1].endswith("00:00:30,000")
    assert srt.count("word") == 60


# --- Japanese ---

def test_japanese_sentences_join_without_spaces():
    joined = join_sentences([Segment(0, 0, 1, "今日は機械学習に"), Segment(1, 1, 2, "ついて話します。"),
                             Segment(2, 2, 3, "質問は?")])
    assert [s.text for s in joined] == ["今日は機械学習について話します。", "質問は?"]


def test_japanese_lines_are_checked_by_character():
    pair, source = Pair("ja", "vi"), "今日は機械学習について話したいと思います。"
    good = "Hôm nay tôi muốn nói về học máy."
    assert is_valid({"source": source, "translation": good}, source, pair)
    assert not is_valid({"source": "質問は最後にお願いします。", "translation": good}, source, pair)
    assert not is_valid({"source": source, "translation": "Hôm nay"}, source, pair)


def test_prompt_names_the_languages():
    assert "Japanese" in make_prompt(Pair("ja", "en")) and "natural English" in make_prompt(Pair("ja", "en"))
    assert "Japanese" not in make_prompt(Pair())


def test_japanese_subtitles_are_short_and_keep_every_character():
    text = "今日は、機械学習についてお話ししたいと思います。機械学習とは、例を使ってコンピューターに教える方法です。"
    lines = [line for b in to_srt([Segment(0, 0, 9, text)], "text").strip().split("\n\n")
             for line in b.split("\n")[2:]]
    assert "".join(lines) == text
    assert all(len(line) <= 23 and line[0] not in "、。！？" for line in lines)


# --- Vietnamese to Japanese ---

def test_vietnamese_lines_are_checked_against_japanese():
    pair, source = Pair("vi", "ja"), "Hôm nay tôi muốn nói về phương pháp học máy."
    good = "今日は機械学習の方法についてお話しします。"
    assert is_valid({"source": source, "translation": good}, source, pair)
    assert is_valid({"source": unicodedata.normalize("NFD", source), "translation": good}, source, pair)
    assert not is_valid({"source": "Cảm ơn các bạn đã lắng nghe.", "translation": good}, source, pair)
    assert not is_valid({"source": source, "translation": "今日"}, source, pair)
    assert "です・ます" in make_prompt(pair) and "です・ます" not in make_prompt(Pair("ja", "vi"))


# --- Conversations ---

def test_conversation_retry_fills_in_whichever_language_is_missing():
    client = FakeChat(good, good)
    segments = [Segment(0, 0, 1, "Chào anh.", ""), Segment(1, 1, 2, "", "はい。", swapped=True),
                Segment(2, 2, 3, "Vâng.", "はい。", swapped=True)]
    list(translate(client, segments, CONVERSATION))
    assert [(s.text, s.translation) for s in segments] == [
        ("Chào anh.", "vi-0"), ("vi-1", "はい。"), ("Vâng.", "はい。")]
    assert client.requests == [{"0": "Chào anh."}, {"1": "はい。"}]


def test_conversation_downloads_put_what_was_said_first():
    segments = [Segment(0, 0, 1, "Chào anh.", "こんにちは。"), Segment(1, 5, 6, "", "はい。", swapped=True)]
    assert to_txt(segments, ("text", "translation")) == (
        "[00:00] Chào anh.\nこんにちは。\n\n[00:05] はい。\n[not translated]\n")
