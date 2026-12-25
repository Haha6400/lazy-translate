from dataclasses import dataclass
from pathlib import Path


@dataclass
class Segment:
    id: int
    start: float  # seconds from the start of the full recording
    end: float
    text: str  # what was said
    translation: str = ""  # empty until translated
    # In a conversation, `text` and `translation` always hold the same language each, so that
    # everyone can read one column. True means `translation` was said and `text` is its translation.
    swapped: bool = False


@dataclass
class Chunk:
    path: Path
    offset: float  # where this chunk starts in the full recording


class AppError(Exception):
    """A problem with a message that is safe and useful to show the user."""
