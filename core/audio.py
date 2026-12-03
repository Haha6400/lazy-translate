"""Convert a recording for Whisper and split it into uploadable chunks."""
import json
import re
import subprocess
from pathlib import Path

from core.models import AppError, Chunk

MAX_DURATION = 2 * 60 * 60
CHUNK_SECONDS = 10 * 60  # 16 kHz mono 16-bit: at most ~19 MB, below Groq's 25 MB
MIN_CHUNK_SECONDS = 60
SILENCE_FILTER = "silencedetect=noise=-35dB:d=0.4"


def prepare(source: Path, workdir: Path) -> list[Chunk]:
    duration = _duration(source)
    if duration > MAX_DURATION:
        raise AppError("This recording is longer than 2 hours. Please split it and try again.")

    full = workdir / "full.flac"
    log = _run(
        "ffmpeg", "-nostdin", "-hide_banner", "-y", "-i", str(source), "-vn",
        "-af", SILENCE_FILTER,
        "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", str(full),
    ).stderr
    duration = _duration(full)
    silences = parse_silences(log, duration)
    if sum(end - start for start, end in silences) >= duration - 0.1:
        raise AppError("No speech found: this recording is silent.")

    bounds = [0.0, *cut_points(duration, silences), duration]
    if len(bounds) == 2:
        return [Chunk(full, 0.0)]
    chunks = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        path = workdir / f"chunk{i:03}.flac"
        _run("ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}",
             "-i", str(full), "-t", f"{end - start:.3f}", str(path))
        chunks.append(Chunk(path, start))
    return chunks


def parse_silences(log: str, duration: float) -> list[tuple[float, float]]:
    silences, start = [], None
    for kind, value in re.findall(r"silence_(start|end): (-?[\d.]+)", log):
        if kind == "start":
            start = max(0.0, float(value))
        elif start is not None:
            silences.append((start, float(value)))
            start = None
    if start is not None:  # still silent at the end of the file
        silences.append((start, duration))
    return silences


def cut_points(duration: float, silences: list[tuple[float, float]]) -> list[float]:
    """Cut at the last silence in each window, or at the limit if there is none."""
    cuts, start = [], 0.0
    while duration - start > CHUNK_SECONDS:
        limit = start + CHUNK_SECONDS
        middles = [(a + b) / 2 for a, b in silences]
        usable = [m for m in middles if start + MIN_CHUNK_SECONDS <= m <= limit]
        start = max(usable, default=limit)
        cuts.append(start)
    return cuts


def _duration(path: Path) -> float:
    result = _run("ffprobe", "-v", "error", "-select_streams", "a:0",
                  "-show_entries", "stream=codec_type:format=duration",
                  "-of", "json", str(path))
    info = json.loads(result.stdout)
    try:
        duration = float(info["format"]["duration"])
    except (KeyError, ValueError):
        duration = 0.0
    if not info.get("streams") or duration <= 0:
        raise AppError("This file has no audio in it.")
    return duration


def _run(*command: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, check=True, capture_output=True,
                              text=True, errors="replace")
    except FileNotFoundError:
        raise AppError("ffmpeg is not installed on this computer or server.") from None
    except subprocess.CalledProcessError:
        raise AppError("This file can't be read. It may be damaged or in an unsupported format.") from None
