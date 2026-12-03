"""Speech to text."""
from groq import BadRequestError

from core.groq_api import call
from core.languages import ends_sentence, join, length
from core.models import AppError, Chunk, Segment

MODEL = "whisper-large-v3"
MAX_GAP = 2.0  # seconds
MAX_JOINED_WORDS = 40
# Whisper often leaves out Japanese punctuation unless the prompt shows some.
JAPANESE_STYLE = "こんにちは。はい、これから会話を始めます。"


def transcribe(client, chunk: Chunk, spoken: str = "en", terms: str = "",
               on_wait=lambda seconds: None) -> list[Segment]:
    """Transcribe one chunk. Pass all chunks' results to join_sentences() next."""
    audio = chunk.path.read_bytes()
    # The prompt can hold 224 tokens, and Japanese uses about one per character.
    prompt = JAPANESE_STYLE + terms[:150] if spoken == "ja" else terms
    try:
        result = call(lambda: client.audio.transcriptions.create(
            file=(chunk.path.name, audio),
            model=MODEL,
            language=spoken,
            response_format="verbose_json",
            temperature=0,
            prompt=prompt,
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
        if (last and not ends_sentence(last.text)
                and s.start - last.end < MAX_GAP
                and length(last.text) < MAX_JOINED_WORDS):
            last.text = join(last.text, s.text)
            last.end = s.end
        else:
            joined.append(Segment(len(joined), s.start, s.end, s.text))
    return joined
