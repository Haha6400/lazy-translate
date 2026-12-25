"""Real-time translation: tokens for the browser, and the transcript it sends back.

The browser streams the microphone straight to Gemini (components/live.js). It gets a
short-lived token that only works for this exact translation setup, never the API key.
"""
import math
from datetime import UTC, datetime, timedelta

import httpx

from core.languages import NAMES, Pair
from core.models import AppError, Segment

MODEL = "models/gemini-4-live-translate"
TOKEN_URL = "https://generativelanguage.googleapis.com/v1beta/auth_tokens"
SOCKET_URL = ("wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage"
              ".v1beta.GenerativeService.BidiGenerateContentConstrained")
MAX_MINUTES = 120
CONNECTIONS = 30  # Gemini closes a connection after about 10 minutes, so one session needs several
MAX_ROWS = 10_000
MAX_TEXT = 20_000


def make_setup(pair: Pair, both: bool = False) -> dict:
    """`both`: the other language is heard as well. Gemini stays silent for it, because of echoTargetLanguage."""
    instruction = f"Translate into natural spoken {NAMES[pair.target]}. Keep names and technical terms."
    return {
        "model": MODEL,
        "systemInstruction": {"parts": [{"text": instruction}]},
        "inputAudioTranscription": {"languageCodes": [pair.spoken, pair.target] if both else [pair.spoken]},
        "outputAudioTranscription": {},
        "generationConfig": {
            "responseModalities": ["AUDIO"],  # the only kind it offers; the page shows the text
            "translationConfig": {"targetLanguageCode": pair.target, "echoTargetLanguage": False},
        },
    }


def create_session(api_key: str, pair: Pair) -> dict:
    """Return what the browser needs to connect.

    A connection translates into one language only, so a conversation needs one for each direction.
    """
    links = [{"token": _create_token(api_key, setup), "setup": setup, "spoken": p.spoken, "target": p.target}
             for p in pair.directions for setup in [make_setup(p, pair.both)]]
    return {"url": SOCKET_URL, "links": links, "maxMinutes": MAX_MINUTES}


def _create_token(api_key: str, setup: dict) -> str:
    expires = (datetime.now(UTC) + timedelta(minutes=MAX_MINUTES + 10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        response = httpx.post(TOKEN_URL, headers={"x-goog-api-key": api_key}, timeout=20, json={
            "uses": CONNECTIONS,
            "expireTime": expires,
            "newSessionExpireTime": expires,
            "bidiGenerateContentSetup": setup,
        })
    except httpx.HTTPError:
        raise AppError("Can't reach Gemini right now. Please try again in a minute.") from None
    if response.status_code == 429:
        raise AppError("Gemini's usage limit is reached. Please try again later.")
    if response.status_code in (400, 401, 403):
        raise AppError("Gemini refused the request. Check GEMINI_API_KEY in the app's secrets.")
    try:
        return response.raise_for_status().json()["name"]
    except (httpx.HTTPError, ValueError, KeyError):
        raise AppError("Gemini couldn't start a session. Please try again in a minute.") from None


def to_segments(rows, pair: Pair) -> list[Segment]:
    """Check and convert the rows sent by the browser."""
    segments: list[Segment] = []
    for row in rows[:MAX_ROWS] if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        text, translation = _text(row.get("text")), _text(row.get("translation"))
        if text or translation:
            start = _seconds(row.get("start"))
            end = max(start, _seconds(row.get("end")))
            text = text or "[unclear]"
            swapped = pair.both and row.get("spoken") == pair.target
            if swapped:
                text, translation = translation, text
            segments.append(Segment(len(segments), start, end, text, translation, swapped))
    return segments


def _text(value) -> str:
    # Postgres can't store NUL characters
    return value.replace("\x00", "").strip()[:MAX_TEXT] if isinstance(value, str) else ""


def _seconds(value) -> float:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return min(max(float(value), 0.0), MAX_MINUTES * 120)
    return 0.0
