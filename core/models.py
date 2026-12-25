from dataclasses import dataclass
from pathlib import Path


@dataclass
class Segment:
    id: int
    start: float  # seconds from the start of the full recording
    end: float
    text: str  # what was said
    translation: str = ""  # empty until translated


@dataclass
class Chunk:
    path: Path
    offset: float  # where this chunk starts in the full recording


class AppError(Exception):
    """A problem with a message that is safe and useful to show the user."""
