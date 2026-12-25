"""Build the .txt and .srt downloads."""
import re
import textwrap

from core.models import Segment

NOT_TRANSLATED = "[not translated]"
LINE_CHARS = 42
JAPANESE_LINE_CHARS = 20  # full-width characters take twice the space
CAPTION_LINES = 2


def clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{secs:02}" if hours else f"{minutes:02}:{secs:02}"


def text_of(segment: Segment, part: str) -> str:
    """`part` is "text" (what was said, except in a swapped line) or "translation"."""
    return getattr(segment, part) or NOT_TRANSLATED


def to_txt(segments: list[Segment], parts: tuple[str, ...]) -> str:
    return "\n\n".join(
        # What was said comes first
        f"[{clock(s.start)}] " + "\n".join(text_of(s, part) for part in (parts[::-1] if s.swapped else parts))
        for s in segments
    ) + "\n"


def to_srt(segments: list[Segment], part: str) -> str:
    """Split long segments into captions, sharing the time by text length."""
    captions = []
    for s in segments:
        lines = _wrap(text_of(s, part))
        pages = ["\n".join(lines[i:i + CAPTION_LINES])
                 for i in range(0, len(lines), CAPTION_LINES)]
        total, start = sum(map(len, pages)), s.start
        for page in pages:
            end = start + (s.end - s.start) * len(page) / total
            captions.append(f"{len(captions) + 1}\n{_srt_time(start)} --> {_srt_time(end)}\n{page}\n")
            start = end
    return "\n".join(captions)


def _wrap(text: str) -> list[str]:
    if not re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text):
        return textwrap.wrap(text, LINE_CHARS)
    # Japanese has no spaces: prefer to break after punctuation, and never start a line with it.
    limit, lines = JAPANESE_LINE_CHARS, []
    while len(text) > limit:
        stops = [m.end() for m in re.finditer(r"[、。！？」]+", text[:limit]) if m.end() >= limit // 2]
        cut = stops[-1] if stops else limit
        cut += len(re.match(r"[、。！？」ーっゃゅょッャュョ]*", text[cut:]).group())
        lines.append(text[:cut].strip())
        text = text[cut:].strip()
    return [*lines, text] if text else lines


def _srt_time(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02}:{ms // 60_000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
