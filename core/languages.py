"""Supported languages, and measuring text that may have no spaces between words."""
import re
import unicodedata
from dataclasses import dataclass

NAMES = {"en": "English", "ja": "Japanese", "vi": "Vietnamese"}
TARGETS = {"en": ["vi"], "ja": ["vi", "en"], "vi": ["ja"]}  # spoken language -> what it can be translated into

_JAPANESE = r"\u3005\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f"
_TOKEN = re.compile(rf"[{_JAPANESE}]|[^\W{_JAPANESE}]+")
_ENDS_JAPANESE = re.compile(rf"[{_JAPANESE}\u3000-\u303f\uff01-\uff1f]$")
_SENTENCE_END = re.compile(r"[.!?…。！？][\"'”’」』）)]*$")


@dataclass(frozen=True)
class Pair:
    spoken: str = "en"
    target: str = "vi"
    both: bool = False  # a conversation: either language may be spoken

    def __str__(self) -> str:
        return f"{NAMES[self.spoken]} {'↔' if self.both else '→'} {NAMES[self.target]}"

    @property
    def directions(self) -> "list[Pair]":
        """What has to be translated into what."""
        if not self.both:
            return [self]
        return [Pair(self.spoken, self.target), Pair(self.target, self.spoken)]


CONVERSATION = Pair("vi", "ja", both=True)


def tokens(text: str) -> list[str]:
    """Words, or single characters for Japanese."""
    # Vietnamese accents can be stored in two ways; NFC makes them comparable.
    return _TOKEN.findall(unicodedata.normalize("NFC", text).lower())


def length(text: str) -> float:
    """Length in words. Two Japanese characters count as about one English word."""
    return sum(0.5 if re.match(f"[{_JAPANESE}]", t) else 1 for t in tokens(text))


def join(first: str, second: str) -> str:
    return first + ("" if _ENDS_JAPANESE.search(first) else " ") + second


def ends_sentence(text: str) -> bool:
    return bool(_SENTENCE_END.search(text))
