import hashlib
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

from core import storage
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
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    saved: int | None = None  # how many lines were untranslated when last saved
    saved_name: str = ""
    save_error: str = ""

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


def secret(name: str) -> str:
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return ""


def user_id() -> str:
    """A permanent id for the signed-in account, or "" when sign-in isn't set up.

    Emails can change or be reassigned, so the provider's own id is used instead.
    """
    if not secret("auth") or not st.user.is_logged_in:
        return ""
    return f"{st.user['iss']}|{st.user['sub']}"


def is_allowed() -> bool:
    """Check the optional ALLOWED_EMAILS list. Without one, any account may sign in."""
    # In TOML, a line placed below [auth] becomes part of it, so look there too.
    allowed = secret("ALLOWED_EMAILS") or secret("auth").get("ALLOWED_EMAILS")
    if not allowed:
        return True
    if isinstance(allowed, str):
        allowed = allowed.split(",")
    email = str(st.user.get("email") or "").lower()
    return st.user.get("email_verified") is True and email in [a.strip().lower() for a in allowed]


def show_account(running: bool) -> None:
    with st.container(horizontal=True, horizontal_alignment="right",
                      vertical_alignment="center", key="account"):
        st.caption(plain(str(st.user.get("email") or "Signed in")), width="content")
        st.button("Sign out", key="sign_out", on_click=st.logout, type="tertiary", disabled=running)


def run(job: Job, audio, terms: str, results) -> None:
    if not secret("GROQ_API_KEY"):
        raise AppError("GROQ_API_KEY is missing from the app's secrets.")
    client = make_client(secret("GROQ_API_KEY"))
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


def show_results(segments: list[Segment], name: str, key: str) -> None:
    def download(label, data, filename, mime="text/plain"):
        st.download_button(label, data.encode("utf-8"), filename, mime, on_click="ignore",
                           key=f"{key}-{label}")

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


def show_hero() -> None:
    st.html("""
        <div class="hero">
          <div class="eyebrow">Lazy Translate</div>
          <h1>English audio, <em>in Vietnamese.</em></h1>
          <p class="lead">Upload a recording or use your microphone. Get the English transcript
          and the Vietnamese translation side by side, ready to download.</p>
        </div>
    """)


def show_sign_in() -> None:
    with st.container(horizontal=True, horizontal_alignment="center"):
        st.button("Sign in with Google", key="sign_in", on_click=st.login)
    st.html("""
        <div class="hero"><div class="facts"><span>Only you can see what you save</span></div></div>
    """)


def show_picker(running: bool) -> None:
    with st.container(horizontal=True, horizontal_alignment="center", key="picker"):
        st.button("Upload a file", key="pick_upload", on_click=pick, args=("upload",),
                  disabled=running)
        st.button("Record", key="pick_record", on_click=pick, args=("record",), disabled=running)
        st.button("Real-time translation (coming soon)", key="pick_realtime", disabled=True)
    st.html("""
        <div class="hero"><div class="facts">
          <span>Up to 2 hours</span><span>Text and subtitles</span><span>Saved only if you choose</span>
        </div></div>
    """)


def pick(source: str) -> None:
    st.session_state.source = source


def choose_audio(running: bool):
    """Return the audio from the chosen source, and a name for its downloads."""
    source = st.session_state.setdefault("source", "upload")
    # Both are always drawn and one is hidden, because Streamlit forgets inputs that aren't drawn.
    hidden = "record" if source == "upload" else "upload"
    # Hide Streamlit's wrapper around it too, or the empty wrapper leaves a gap in the card.
    st.html(f"""<style>[data-testid="stLayoutWrapper"]:has(> .st-key-{hidden}_panel)
                {{ display: none; }}</style>""")
    with st.container(key="upload_panel"):
        st.html('<div class="card-label">Upload a file</div>')
        upload = st.file_uploader("English recording (.m4a, up to 200 MB and 2 hours)",
                                  type=["m4a"], key="upload", disabled=running)
        if upload:
            st.audio(upload, format="audio/mp4")
    with st.container(key="record_panel"):
        st.html('<div class="card-label">Record</div>')
        recording = st.audio_input("Speak in English", key="recording", disabled=running)
        st.caption("Best for up to 20 minutes. Keep this page open and your screen on: "
                   "the recording is only sent when you stop.")
        if recording:
            st.download_button("Download recording (.wav)", recording, "recording.wav",
                               "audio/wav", on_click="ignore")
    if source == "record":
        return recording, "recording"
    return upload, Path(upload.name).stem if upload else ""


def start() -> None:
    st.session_state.running = True


def save(job: Job, default_name: str) -> None:
    name = st.session_state[f"name-{job.id}"].strip() or default_name
    job.save_error = ""
    try:
        storage.save(secret("DATABASE_URL"), user_id(), job.id, name, job.segments)
    except AppError as error:
        job.save_error = str(error)
    else:
        job.saved, job.saved_name = job.untranslated, name
        st.session_state.pop("history", None)  # reload the list


def show_save(job: Job, default_name: str) -> None:
    if not secret("DATABASE_URL") or not user_id():
        st.caption("To save transcripts here, set up sign-in and DATABASE_URL in the app's secrets.")
        return
    if job.saved == job.untranslated:
        st.markdown(f"Saved as **{plain(job.saved_name)}**")
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.text_input("Name", value=job.saved_name or default_name, max_chars=100,
                      key=f"name-{job.id}")
        st.button("Save", key="save", on_click=save, args=(job, default_name))
    if job.save_error:
        st.error(job.save_error)


def show_history(running: bool) -> None:
    url = secret("DATABASE_URL")
    if not url or not user_id():
        return
    with st.container(key="history_card"):
        st.html('<div class="card-label">Saved transcripts</div>')
        try:
            if "history" not in st.session_state:
                st.session_state.history = storage.list_saved(url, user_id())
        except AppError as error:
            st.error(str(error))
            st.button("Try again", key="history_retry", disabled=running)
            return
        if not st.session_state.history:
            st.caption("Nothing saved yet.")
        for item in st.session_state.history:
            with st.container(horizontal=True, vertical_alignment="center",
                              horizontal_alignment="distribute", key=f"history-row-{item.id}"):
                date = item.created_at.astimezone(timezone()).strftime("%d %b %Y, %H:%M")
                st.markdown(f"**{plain(item.name)}**  \n{date} · {plain(clock(item.duration))}",
                            width="content")
                if st.button("Open", key=f"open-{item.id}", disabled=running):
                    open_saved(item)


def timezone() -> ZoneInfo:
    try:
        return ZoneInfo(st.context.timezone or "UTC")
    except Exception:  # an unknown name sent by the browser
        return ZoneInfo("UTC")


@st.dialog("Saved transcript", width="large")
def open_saved(item: storage.Saved) -> None:
    url = secret("DATABASE_URL")
    try:
        segments = storage.load(url, user_id(), item.id)
        st.markdown(f"**{plain(item.name)}**")
        show_results(segments, item.name, key="saved")
        with st.popover("Delete"):
            st.write("This can't be undone.")
            if st.button("Delete permanently", key="delete"):
                storage.delete(url, user_id(), item.id)
                for job in st.session_state.get("jobs", {}).values():
                    if job.id == item.id:
                        job.saved = None  # so it can be saved again
                st.session_state.pop("history", None)
                st.rerun()
    except AppError as error:
        st.error(str(error))


def main() -> None:
    st.set_page_config(page_title="Lazy Translate", page_icon="🎧")
    st.html(Path(__file__).parent / "style.css")
    running = st.session_state.get("running", False)
    if secret("auth"):
        if not user_id():
            show_hero()
            show_sign_in()
            return
        show_account(running)
        if not is_allowed():
            st.error("This account doesn't have access to the app.")
            return
    show_hero()
    show_picker(running)
    translator = st.container()
    show_history(running)  # drawn first, so it stays visible during a long translation
    with translator:
        show_translator(running)


def show_translator(running: bool) -> None:
    with st.container(key="input_card"):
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
            st.button(label, key="go", on_click=start, disabled=running)
        status = st.container()

    with st.container(key="result_card"):  # drawn as a card once it holds a table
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
            show_save(job, name)
            show_results(job.segments, name, key="current")


main()
