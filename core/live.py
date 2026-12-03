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


def make_setup(pair: Pair, terms: str = "") -> dict:
    instruction = f"Translate into natural spoken {NAMES[pair.target]}. Keep names and technical terms."
    if terms:
        instruction += f" Vocabulary used in this talk: {terms}"
    return {
        "model": MODEL,
        "systemInstruction": {"parts": [{"text": instruction}]},
        "inputAudioTranscription": {"languageCodes": [pair.spoken]},
        "outputAudioTranscription": {},
        "generationConfig": {
            "responseModalities": ["AUDIO"],  # the only kind it offers; the page shows the text
            "translationConfig": {"targetLanguageCode": pair.target, "echoTargetLanguage": False},
        },
    }


def create_session(api_key: str, pair: Pair, terms: str = "") -> dict:
    """Return what the browser needs to connect."""
    setup = make_setup(pair, terms)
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
        token = response.raise_for_status().json()["name"]
    except (httpx.HTTPError, ValueError, KeyError):
        raise AppError("Gemini couldn't start a session. Please try again in a minute.") from None
    return {"url": SOCKET_URL, "token": token, "setup": setup, "maxMinutes": MAX_MINUTES,
            "spoken": pair.spoken, "target": pair.target}


def to_segments(rows) -> list[Segment]:
    """Check and convert the rows sent by the browser."""
    segments: list[Segment] = []
    for row in rows[:MAX_ROWS] if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        text, translation = _text(row.get("text")), _text(row.get("translation"))
        if text or translation:
            start = _seconds(row.get("start"))
            end = max(start, _seconds(row.get("end")))
            segments.append(Segment(len(segments), start, end, text or "[unclear]", translation))
    return segments


def _text(value) -> str:
    # Postgres can't store NUL characters
    return value.replace("\x00", "").strip()[:MAX_TEXT] if isinstance(value, str) else ""


def _seconds(value) -> float:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return min(max(float(value), 0.0), MAX_MINUTES * 120)
    return 0.0
