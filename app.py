import base64
import hashlib
import re
import tempfile
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

from core import live, storage
from core.audio import prepare
from core.export import clock, text_of, to_srt, to_txt
from core.groq_api import make_client
from core.languages import CONVERSATION, NAMES, TARGETS, Pair
from core.models import AppError, Segment
from core.transcribe import join_sentences, transcribe
from core.translate import translate

HERE = Path(__file__).parent
SOURCES = {"upload": "Upload a file", "record": "Record", "live": "Real-time translation"}
live_component = st.components.v2.component(
    "live_translation",
    html=(HERE / "components/live.html").read_text(),
    css=(HERE / "components/live.css").read_text(),
    js=(HERE / "components/live.js").read_text(),
)

# Streamlit can only set the browser tab icon. For the phone's home screen, replace the icon link
# of the page. On Community Cloud the app runs in a frame, so the link is in the parent page.
PHONE_ICON = """<script>
try {
  const page = window.parent.document;
  const link = page.querySelector('link[rel="apple-touch-icon"]') ?? page.createElement("link");
  link.rel = "apple-touch-icon";
  link.href = new URL("app/static/icon-phone.png", document.baseURI).href;
  page.head.append(link);
} catch { /* not allowed here: the default icon stays */ }
</script>"""


@st.cache_data
def art_css() -> str:
    """The drawings in art/ as CSS variables. st.html removes inline SVG, so they are backgrounds."""
    images = (f'--{f.stem}: url("data:image/svg+xml;base64,{base64.b64encode(f.read_bytes()).decode()}");'
              for f in sorted((HERE / "art").glob("*.svg")))
    return f"<style>:root {{ {' '.join(images)} }}</style>"


@dataclass
class Job:
    """Progress for one recording, kept so a retry continues where it stopped."""
    pair: Pair = Pair()
    chunks: dict[int, list[Segment]] = field(default_factory=dict)
    transcript: list[Segment] = field(default_factory=list)  # reused from another target language
    segments: list[Segment] = field(default_factory=list)  # set once transcription is complete
    error: str = ""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    saved: int | None = None  # how many lines were untranslated when last saved
    saved_name: str = ""
    save_error: str = ""

    @property
    def untranslated(self) -> int:
        return sum(not (s.text and s.translation) for s in self.segments)

    @property
    def done(self) -> bool:
        return bool(self.segments) and not self.untranslated


def get_job(audio, pair: Pair) -> Job:
    hashes = st.session_state.setdefault("hashes", {})
    if audio.file_id not in hashes:
        hashes[audio.file_id] = hashlib.sha256(audio.getbuffer()).hexdigest()
    jobs = st.session_state.setdefault("jobs", {})
    key = (hashes[audio.file_id], pair)
    if key not in jobs:
        jobs[key] = Job(pair)
    job = jobs[key]
    if not job.segments and not job.transcript:
        # The same recording may already be transcribed for another target language.
        for (audio_hash, other), done in jobs.items():
            if (audio_hash, other.spoken) == (key[0], pair.spoken) and done.segments:
                job.transcript = done.segments
                break
    return job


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


def run(job: Job, audio, results) -> None:
    if not secret("GROQ_API_KEY"):
        raise AppError("GROQ_API_KEY is missing from the app's secrets.")
    client = make_client(secret("GROQ_API_KEY"))
    progress = st.progress(0.0, "Preparing the audio…")

    if not job.segments and job.transcript:
        job.segments = [replace(s, translation="") for s in job.transcript]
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
                job.chunks[i] = transcribe(client, chunk, job.pair.spoken, lambda s: show(waiting(s)))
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
            show_side_by_side(job.segments, job.pair, pending="…")

    refresh()
    for _ in translate(client, job.segments, job.pair, lambda s: show_translation(waiting(s))):
        refresh()
    if job.untranslated:
        raise AppError(f"{job.untranslated} lines could not be translated.")


def waiting(seconds: float) -> str:
    return f" (waiting {seconds:.0f}s for Groq)"


def plain(text: str) -> str:
    """Escape Markdown, so speech like "$5 to $10" shows as written."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|$~:<>&])", r"\\\1", text)


def show_side_by_side(segments: list[Segment], pair: Pair, pending: str = "") -> None:
    def cell(s: Segment, part: str) -> str:
        text = plain(getattr(s, part) or pending or text_of(s, part))
        said = pair.both and part == ("translation" if s.swapped else "text")
        return f"**{text}**" if said else text  # in a conversation, show which language was spoken

    st.table([
        {"Time": plain(clock(s.start)), NAMES[pair.spoken]: cell(s, "text"),
         NAMES[pair.target]: cell(s, "translation")}
        for s in segments
    ], hide_index=True)


def show_one_language(segments: list[Segment], part: str) -> None:
    st.markdown("\n\n".join(
        f"**{plain(clock(s.start))}** {plain(text_of(s, part))}" for s in segments))


def show_results(segments: list[Segment], pair: Pair, name: str, key: str) -> None:
    def download(label, data, filename, mime="text/plain"):
        st.download_button(label, data.encode("utf-8"), filename, mime, on_click="ignore",
                           key=f"{key}-{label}")

    both, said, translated = st.tabs(["Side by side", NAMES[pair.spoken], NAMES[pair.target]])
    with both:
        download("Download both (.txt)", to_txt(segments, ("text", "translation")),
                 f"{name}.{pair.spoken}-{pair.target}.txt")
        show_side_by_side(segments, pair)
    for tab, part, language in ((said, "text", pair.spoken), (translated, "translation", pair.target)):
        title = NAMES[language]
        with tab:
            with st.container(horizontal=True):
                download(f"Download {title} (.txt)", to_txt(segments, (part,)),
                         f"{name}.{language}.txt")
                download(f"Download {title} subtitles (.srt)", to_srt(segments, part),
                         f"{name}.{language}.srt", "application/x-subrip")
            show_one_language(segments, part)


def show_hero() -> None:
    st.html("""
        <div class="hero">
          <div class="name">Lazy Translate</div>
          <h1>Every word, translated.</h1>
          <p class="lead">Upload a recording, use your microphone or translate live, in English,
          Japanese or Vietnamese. See the transcript and translation side by side.</p>
        </div>
    """)


def building():
    """The house that holds the main card: the drawing with its roof, and the ground floor to fill."""
    with st.container(key="building", gap=None):
        st.html("""
            <div class="house" role="img" aria-label="A tiled-roof house with tape reels for windows and
            a cat in headphones asleep on its balcony. One side says Hello, the other Xin chào."></div>
            <div class="roof"></div>
        """)
        return st.container(key="ground_floor", gap=None)


def show_facts(*facts: str) -> None:
    st.html(f'<div class="facts">{"".join(f"<span>{fact}</span>" for fact in facts)}</div>')


def show_sign_in() -> None:
    with building():
        with st.container(key="sign_in_card", horizontal_alignment="center"):
            st.button("Sign in with Google", key="sign_in", on_click=st.login, type="primary")
        show_facts("Only you can see what you save")


def show_picker(running: bool) -> None:
    with st.container(horizontal=True, key="picker"):
        for source, title in SOURCES.items():
            st.button(title, key=f"pick_{source}", on_click=pick, args=(source,), disabled=running,
                      type="primary" if source == st.session_state.source else "secondary")


def pick(source: str) -> None:
    st.session_state.source = source
    if source != "live" and st.session_state.get("spoken") == "both":
        st.session_state.spoken = CONVERSATION.spoken  # conversations are only for real time


def choose_audio(running: bool):
    """Return the audio from the chosen source, and a name for its downloads."""
    source = st.session_state.source
    # Both are always drawn and only one is shown, because Streamlit forgets inputs that aren't drawn.
    # Hide Streamlit's wrapper around them too, or the empty wrapper leaves a gap in the card.
    for panel in {"upload", "record"} - {source}:
        st.html(f"""<style>[data-testid="stLayoutWrapper"]:has(> .st-key-{panel}_panel)
                    {{ display: none; }}</style>""")
    with st.container(key="upload_panel"):
        upload = st.file_uploader("Recording (.m4a, up to 200 MB and 2 hours)",
                                  type=["m4a"], key="upload", disabled=running)
        if upload:
            st.audio(upload, format="audio/mp4")
    with st.container(key="record_panel"):
        # Never disabled: Streamlit drops a recording that arrives while its widget is being disabled.
        # Recording again during a run interrupts it and starts over with the new recording.
        recording = st.audio_input("Record your voice", key="recording", on_change=recorded)
        st.caption("Choose the languages first: transcribing and translating start when you stop. "
                   "Best for up to 20 minutes. Keep this page open and your screen on, because "
                   "the recording is only sent when you stop.")
        if recording:
            st.download_button("Download recording (.wav)", recording, "recording.wav",
                               "audio/wav", on_click="ignore")
    if source == "record":
        return recording, "recording"
    return upload, Path(upload.name).stem if upload else ""


def choose_languages(disabled: bool) -> Pair:
    live_only = {"both": f"{NAMES[CONVERSATION.spoken]} ↔ {NAMES[CONVERSATION.target]}"}
    names = NAMES | (live_only if st.session_state.source == "live" else {})
    with st.container(horizontal=True, key="languages"):
        spoken = st.segmented_control("From", list(names), format_func=names.get, default="en",
                                      required=True, key="spoken", disabled=disabled)
        if spoken == "both":
            st.caption("For a conversation: Vietnamese is translated into Japanese, and Japanese into Vietnamese.")
            return CONVERSATION
        # One control per spoken language, because the choices differ.
        target = st.segmented_control("To", TARGETS[spoken], format_func=NAMES.get, required=True,
                                      default=TARGETS[spoken][0], key=f"target-{spoken}",
                                      disabled=disabled)
    return Pair(spoken, target)


def live_started() -> None:
    """Start was pressed and the microphone is on: give the browser a token."""
    session = {"id": st.session_state.live.start}
    pair = st.session_state.live_pair
    try:
        session |= live.create_session(secret("GEMINI_API_KEY"), pair)
    except AppError as error:
        session["error"] = str(error)
    st.session_state.live_session = session
    st.session_state.live_active = True


def live_done() -> None:
    result = st.session_state.live.done or {}
    segments = live.to_segments(result.get("rows"), st.session_state.live_pair)
    if segments:
        st.session_state.live_job = Job(st.session_state.live_pair, segments=segments)
    st.session_state.live_session = None
    st.session_state.live_active = False


def show_live(pair: Pair) -> Job | None:
    """Draw the real-time panel. Returns the last finished session, if there is one."""
    active = st.session_state.get("live_active", False)
    if not secret("GEMINI_API_KEY"):
        st.caption("To use real-time translation, add GEMINI_API_KEY to the app's secrets.")
        return None
    if not active:
        st.session_state.live_pair = pair  # fixed while a session is running
    live_component(
        key="live", data={"session": st.session_state.get("live_session"), "active": active},
        on_start_change=live_started, on_done_change=live_done,
    )
    st.caption("Your microphone is sent to Google Gemini while this is on. On its free tier, Google may "
               "use it to improve its products, so ask the people you record first. Keep this page open. Save or "
               "download the result before starting again.")
    return None if active else st.session_state.get("live_job")


def start() -> None:
    st.session_state.running = True


def recorded() -> None:
    """A recording was finished or cleared. show_translator() starts the work if there is one."""
    st.session_state.auto_start = True


def save(job: Job, default_name: str) -> None:
    name = st.session_state[f"name-{job.id}"].strip() or default_name
    job.save_error = ""
    try:
        storage.save(secret("DATABASE_URL"), user_id(), job.id, name, job.segments, job.pair)
    except AppError as error:
        job.save_error = str(error)
    else:
        job.saved, job.saved_name = job.untranslated, name
        st.session_state.pop("history", None)  # reload the list


def discard(job: Job) -> None:
    """Forget an unsaved result. An uploaded or recorded file stays, so it can be run again."""
    jobs = st.session_state.get("jobs", {})
    for key in [k for k, j in jobs.items() if j is job]:
        del jobs[key]
    if st.session_state.get("live_job") is job:
        st.session_state.live_job = None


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
        st.button("Save", key="save", on_click=save, args=(job, default_name), type="primary")
        with st.popover("Discard", key="discard_menu"):
            st.write("Remove this result without saving it? This can't be undone.")
            st.button("Discard result", key="discard", on_click=discard, args=(job,))
    if job.save_error:
        st.error(job.save_error)


def show_history(running: bool) -> None:
    url = secret("DATABASE_URL")
    if not url or not user_id():
        return
    with st.container(key="history_card"):
        st.html('<div class="arch"><h2>Saved transcripts</h2></div>')
        try:
            # After an update, an open page can still hold entries made by the previous version.
            if not all(isinstance(i, storage.Saved) for i in st.session_state.get("history", [None])):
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
                st.markdown(f"**{plain(item.name)}**  \n{date} · {plain(clock(item.duration))} · {item.pair}",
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
        show_results(segments, item.pair, item.name, key="saved")
        with st.popover("Delete"):
            st.write("This can't be undone.")
            if st.button("Delete permanently", key="delete"):
                storage.delete(url, user_id(), item.id)
                for job in [*st.session_state.get("jobs", {}).values(), st.session_state.get("live_job")]:
                    if job and job.id == item.id:
                        job.saved = None  # so it can be saved again
                st.session_state.pop("history", None)
                st.rerun()
    except AppError as error:
        st.error(str(error))


def main() -> None:
    st.set_page_config(page_title="Lazy Translate", page_icon=str(HERE / "static/icon.png"))
    st.html(art_css())
    st.html(HERE / "style.css")
    st.html(PHONE_ICON, unsafe_allow_javascript=True)
    running = st.session_state.get("running", False)
    if secret("auth"):
        if not user_id():
            show_hero()
            show_sign_in()
            return
        show_account(running or st.session_state.get("live_active", False))
        if not is_allowed():
            st.error("This account doesn't have access to the app.")
            return
    st.session_state.setdefault("source", "upload")
    locked = running or st.session_state.get("live_active", False)
    show_hero()
    with building():
        show_picker(locked)
        card = st.container(key="input_card")
        show_facts("Up to 2 hours", "Text and subtitles", "Saved only if you choose")
    result_card = st.container(key="result_card")  # drawn as a card once it holds a table
    show_history(locked)  # drawn first, so it stays visible during a long translation
    show_translator(running, card, result_card)


def show_translator(running: bool, card, result_card) -> None:
    with card:
        st.html(f'<h2 class="card-title">{SOURCES[st.session_state.source]}</h2>')
        pair = choose_languages(running or st.session_state.get("live_active", False))
        audio, name = choose_audio(running)
        if st.session_state.source == "live":
            job, name = show_live(pair), "Live session"
        elif audio:
            job = get_job(audio, pair)
        else:
            job = None
        auto_start = st.session_state.pop("auto_start", False)
        if not job:
            st.session_state.running = False
            return
        if auto_start and st.session_state.source == "record" and not job.done:
            start()
            st.rerun()
        if not job.done:
            label = ("Retry translation" if job.segments else "Translate" if job.transcript
                     else "Continue" if job.chunks else "Transcribe and translate")
            st.button(label, key="go", on_click=start, disabled=running, type="primary")
        status = st.container()

    with result_card:
        results = st.empty()
    if running:
        job.error = ""
        try:
            with status:
                run(job, audio, results)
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
            show_results(job.segments, job.pair, name, key="current")


main()
