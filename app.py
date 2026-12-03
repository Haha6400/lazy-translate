import hashlib
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import streamlit as st

from core.audio import prepare
from core.export import clock, text_of, to_srt, to_txt
from core.groq_api import make_client
from core.models import AppError, Segment
from core.transcribe import join_sentences, transcribe
from core.translate import translate


@dataclass
class Job:
    """Progress for one recording, kept so a retry continues where it stopped."""
    chunks: dict[int, list[Segment]] = field(default_factory=dict)
    segments: list[Segment] = field(default_factory=list)  # set once transcription is complete
    error: str = ""

    @property
    def untranslated(self) -> int:
        return sum(not s.vi for s in self.segments)

    @property
    def done(self) -> bool:
        return bool(self.segments) and not self.untranslated


def get_job(audio, terms: str) -> Job:
    hashes = st.session_state.setdefault("hashes", {})
    if audio.file_id not in hashes:
        hashes[audio.file_id] = hashlib.sha256(audio.getbuffer()).hexdigest()
    jobs = st.session_state.setdefault("jobs", {})
    return jobs.setdefault((hashes[audio.file_id], terms), Job())


def api_key() -> str:
    try:
        return st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        raise AppError("GROQ_API_KEY is missing from the app's secrets.") from None


def run(job: Job, audio, terms: str, results) -> None:
    client = make_client(api_key())
    progress = st.progress(0.0, "Preparing the audio…")

    if not job.segments:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input"  # ffmpeg detects the format itself
            source.write_bytes(audio.getbuffer())
            chunks = prepare(source, Path(tmp))
            for i, chunk in enumerate(chunks):
                if i in job.chunks:
                    continue
                label = f"Transcribing part {i + 1} of {len(chunks)}"
                show = lambda note="": progress.progress(i / len(chunks), label + note)
                show("…")
                job.chunks[i] = transcribe(client, chunk, terms, lambda s: show(waiting(s)))
        segments = join_sentences([s for i in sorted(job.chunks) for s in job.chunks[i]])
        if not segments:
            raise AppError("No speech found in this recording.")
        job.segments = segments

    def show_translation(note="…"):
        total = len(job.segments)
        finished = total - job.untranslated
        progress.progress(finished / total, f"Translating: {finished} of {total} lines{note}")

    def refresh():
        show_translation()
        with results.container():
            show_side_by_side(job.segments, pending="…")

    refresh()
    for _ in translate(client, job.segments, terms, lambda s: show_translation(waiting(s))):
        refresh()
    if job.untranslated:
        raise AppError(f"{job.untranslated} lines could not be translated.")


def waiting(seconds: float) -> str:
    return f" (waiting {seconds:.0f}s for Groq)"


def plain(text: str) -> str:
    """Escape Markdown, so speech like "$5 to $10" shows as written."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|$~:<>&])", r"\\\1", text)


def show_side_by_side(segments: list[Segment], pending: str = "") -> None:
    st.table([
        {"Time": plain(clock(s.start)), "English": plain(s.en),
         "Vietnamese": plain(s.vi or pending or text_of(s, "vi"))}
        for s in segments
    ], hide_index=True)


def show_one_language(segments: list[Segment], language: str) -> None:
    st.markdown("\n\n".join(
        f"**{plain(clock(s.start))}** {plain(text_of(s, language))}" for s in segments))


def show_results(segments: list[Segment], name: str) -> None:
    def download(label, data, filename, mime="text/plain"):
        st.download_button(label, data.encode("utf-8"), filename, mime, on_click="ignore")

    both, english, vietnamese = st.tabs(["Side by side", "English", "Vietnamese"])
    with both:
        download("Download both (.txt)", to_txt(segments, ("en", "vi")), f"{name}.en-vi.txt")
        show_side_by_side(segments)
    for tab, language, title in ((english, "en", "English"), (vietnamese, "vi", "Vietnamese")):
        with tab:
            with st.container(horizontal=True):
                download(f"Download {title} (.txt)", to_txt(segments, (language,)),
                         f"{name}.{language}.txt")
                download(f"Download {title} subtitles (.srt)", to_srt(segments, language),
                         f"{name}.{language}.srt", "application/x-subrip")
            show_one_language(segments, language)


def choose_audio(running: bool):
    """Return the audio from the open tab, and a name for its downloads."""
    # Both tabs are always drawn, because Streamlit forgets inputs that aren't.
    upload_tab, record_tab = st.tabs(["Upload a file", "Record"], key="source", on_change="rerun")
    with upload_tab:
        upload = st.file_uploader("Recording (.m4a, up to 200 MB and 2 hours)", type=["m4a"],
                                  key="upload", disabled=running)
        if upload:
            st.audio(upload, format="audio/mp4")
    with record_tab:
        recording = st.audio_input("Record in English", key="recording", disabled=running)
        st.caption("Best for up to 20 minutes. Keep this page open and your screen on: "
                   "the recording is only sent when you stop.")
        if recording:
            st.download_button("Download recording (.wav)", recording, "recording.wav",
                               "audio/wav", on_click="ignore")
    if record_tab.open:
        return recording, "recording"
    return upload, Path(upload.name).stem if upload else ""


def start() -> None:
    st.session_state.running = True


def main() -> None:
    st.set_page_config(page_title="Lazy Translate", page_icon="🎧")
    st.title("Lazy Translate")
    st.write("Turn an English recording into English and Vietnamese text.")

    running = st.session_state.get("running", False)
    audio, name = choose_audio(running)
    if not audio:
        st.session_state.running = False
        return
    terms = st.text_input(
        "Key terms (optional)", key="terms", max_chars=400, disabled=running,
        placeholder="machine learning, neural network, Ada Lovelace",
        help="Names and technical words from the recording. They help it spell them correctly. "
             "Only list words that are really spoken.",
    ).strip()
    job = get_job(audio, terms)

    if not job.done:
        label = ("Retry translation" if job.segments
                 else "Continue" if job.chunks else "Transcribe and translate")
        st.button(label, type="primary", on_click=start, disabled=running)

    status = st.container()
    results = st.empty()
    if running:
        job.error = ""
        try:
            with status:
                run(job, audio, terms, results)
        except AppError as error:
            job.error = str(error)
        finally:  # also when the page is interrupted, so the button comes back
            st.session_state.running = False
        st.rerun()

    if job.error:
        status.error(job.error)
    if job.segments:
        with results.container():
            show_results(job.segments, name)


main()
