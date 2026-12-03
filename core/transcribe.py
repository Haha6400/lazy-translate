"""English speech to text."""
from groq import BadRequestError

from core.groq_api import call
from core.models import AppError, Chunk, Segment

MODEL = "whisper-large-v3"
MAX_GAP = 2.0  # seconds
MAX_JOINED_WORDS = 40


def transcribe(client, chunk: Chunk, terms: str = "", on_wait=lambda seconds: None) -> list[Segment]:
    """Transcribe one chunk. Pass all chunks' results to join_sentences() next."""
    audio = chunk.path.read_bytes()
    try:
        result = call(lambda: client.audio.transcriptions.create(
            file=(chunk.path.name, audio),
            model=MODEL,
            language="en",
            response_format="verbose_json",
            temperature=0,
            prompt=terms,
        ), on_wait)
    except BadRequestError:
        raise AppError("Groq couldn't process this audio. If you added key terms, try a shorter list.") from None
    return [
        Segment(i, s["start"] + chunk.offset, s["end"] + chunk.offset, s["text"].strip())
        for i, s in enumerate(result.segments or [])
        if s["text"].strip()
    ]


def join_sentences(segments: list[Segment]) -> list[Segment]:
    """Join sentences Whisper split, so each line can be translated on its own."""
    joined: list[Segment] = []
    for s in segments:
        last = joined[-1] if joined else None
        if (last and not last.en.endswith((".", "?", "!"))
                and s.start - last.end < MAX_GAP
                and len(last.en.split()) < MAX_JOINED_WORDS):
            last.en += " " + s.en
            last.end = s.end
        else:
            joined.append(Segment(len(joined), s.start, s.end, s.en))
    return joined
