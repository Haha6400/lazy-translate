"""Build the .txt and .srt downloads."""
import textwrap

from core.models import Segment

NOT_TRANSLATED = "[not translated]"
LINE_CHARS = 42
CAPTION_LINES = 2


def clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{secs:02}" if hours else f"{minutes:02}:{secs:02}"


def text_of(segment: Segment, language: str) -> str:
    return segment.en if language == "en" else segment.vi or NOT_TRANSLATED


def to_txt(segments: list[Segment], languages: tuple[str, ...]) -> str:
    return "\n\n".join(
        f"[{clock(s.start)}] " + "\n".join(text_of(s, language) for language in languages)
        for s in segments
    ) + "\n"


def to_srt(segments: list[Segment], language: str) -> str:
    """Split long segments into captions, sharing the time by text length."""
    captions = []
    for s in segments:
        lines = textwrap.wrap(text_of(s, language), LINE_CHARS)
        parts = ["\n".join(lines[i:i + CAPTION_LINES])
                 for i in range(0, len(lines), CAPTION_LINES)]
        total, start = sum(map(len, parts)), s.start
        for part in parts:
            end = start + (s.end - s.start) * len(part) / total
            captions.append(f"{len(captions) + 1}\n{_srt_time(start)} --> {_srt_time(end)}\n{part}\n")
            start = end
    return "\n".join(captions)


def _srt_time(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02}:{ms // 60_000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
