# Lazy Translate: Plan

A personal web app: upload an English `.m4a` recording or record in the browser, get the English transcript and a Vietnamese translation, and download both.

## 1. Scope

**In the first version**
- Upload one `.m4a` file, up to 200 MB and 2 hours
- Or record in the browser, best for up to about 20 minutes
- Or translate live while speaking, up to 2 hours, including a conversation in Vietnamese and Japanese
- Transcript with timestamps, from English, Japanese or Vietnamese
- Translation: English → Vietnamese, Japanese → Vietnamese or English, Vietnamese → Japanese
- Each translated line stays next to the line it came from
- Download as `.txt` and `.srt`
- Save transcripts with their translations, then open or delete them later
- Sign-in with Google; each account has its own saved transcripts

**Not in the first version:** speaker names, more languages.

## 2. Key decisions

| Topic | Decision | Why |
|---|---|---|
| App | Streamlit, Python only | FE and BE run as one app, so there is no separate API or server to maintain |
| Hosting | Streamlit Community Cloud, deployed from GitHub | Free, and redeploys on every push. GitHub Pages can't work alone: it only serves static files, so it can't run Python or hide an API key |
| Speech to text | Groq API, `whisper-large-v3` | Made fewer mistakes than the faster `turbo` version on a real recording. Running Whisper on Streamlit's shared, memory-limited servers would be slow and could crash |
| Translation | Groq API, `openai/gpt-oss-120b` | Same account and key as transcription. Quality is checked in phase 1 before anything is built on it |
| Sign-in | Google, through Streamlit's `st.login` | No passwords to store. It comes before uploading, because signing in reloads the page |
| Real-time translation | Gemini Live API, `gemini-4-live-translate` | Made for live speech translation and returns text in both languages. Groq's Whisper isn't a live service |
| Storage | Neon (free Postgres), only when the user clicks **Save** | Streamlit Cloud's disk can be wiped at any time. Neon wakes by itself after being idle. Only text is stored, never audio |

If the Vietnamese isn't good enough, switch translation to a Gemini Flash model. Only `translate.py` and one secret change. On Gemini's free tier, Google may use submitted content to improve its products.

## 3. How it works

```text
Browser ── .m4a or recording ──> Streamlit app (app.py)
                              │
                              ├─ 1. audio.py       ffmpeg: convert and split
                              ├─ 2. transcribe.py  Groq Whisper: English segments
                              ├─ 3. translate.py   Groq LLM: Vietnamese segments
                              └─ 4. export.py      build .txt and .srt
                              │
Browser <── transcript, translation, downloads
```

### Project structure

```text
lazy-translate/
├── app.py                  # FE: the Streamlit page
├── style.css               # page design
├── art/                    # drawings used by style.css
├── components/live.*       # real-time panel (JavaScript, HTML, CSS)
├── core/                   # BE: no Streamlit imports, so it is easy to test
│   ├── languages.py        # language pairs, and measuring text without spaces
│   ├── models.py           # Segment and error types
│   ├── groq_api.py         # retries and readable errors
│   ├── audio.py
│   ├── transcribe.py
│   ├── translate.py
│   ├── export.py
│   ├── live.py             # Gemini tokens for the browser
│   └── storage.py          # saved transcripts in Postgres
├── tests/
├── .streamlit/
│   ├── config.toml         # upload limit, theme
│   └── secrets.toml        # GROQ_API_KEY; never committed
├── requirements.txt        # streamlit, groq (pinned versions)
├── requirements-dev.txt    # adds pytest
├── packages.txt            # ffmpeg, installed by Streamlit Cloud
├── .gitignore
└── README.md
```

## 4. Backend (BE)

Every step passes around the same data:

```python
@dataclass
class Segment:
    id: int
    start: float      # seconds from the start of the full recording
    end: float
    text: str             # what was said
    translation: str = ""  # empty until translated
```

### 4.1 `audio.py`: prepare the file
`prepare(path, workdir) -> list[Chunk]`, where a `Chunk` is a file path plus its start offset.

- Read the duration with `ffprobe`. Reject files that are unreadable, have no audio, or exceed 2 hours.
- Convert to 16 kHz mono FLAC. Whisper uses 16 kHz mono anyway, so this loses nothing useful.
- Split into chunks of at most 10 minutes. Each is under 20 MB, below Groq's 25 MB free-tier limit.
- Cut at the last silence in each 10-minute window (`silencedetect`) to avoid splitting a word. If there is none, cut at 10 minutes.
- Work in a temporary directory that is deleted afterwards, including on failure.

### 4.2 `transcribe.py`: English text
`transcribe(chunk, spoken) -> list[Segment]`

- Call Whisper with the chosen `language`, `response_format="verbose_json"` and `temperature=0`.
- Join sentences that Whisper split across segments, stopping at a pause of 2 seconds or about 40 words. Translating half-sentences caused misaligned lines.
- Add the chunk's offset to each timestamp, then number segments across the whole recording.
- If no speech is found, show a clear message and skip translation.

### 4.3 `translate.py`: Vietnamese text
`translate(segments, pair) -> list[Segment]`

- Send segments in batches of about 400 English words, with the previous few segments as context so pronouns and terms stay consistent.
- Use a strict JSON schema that returns `id`, `source` (the source line copied back) and `translation` for each segment.
- Accept a line only if `source` matches and `translation` isn't suspiciously short. Checking IDs alone isn't enough: in testing, every ID came back but the Vietnamese was shifted by one line.
- Retry rejected lines up to twice, then mark any that remain as untranslated.
- Prompt rules: natural Vietnamese, keep names and technical terms, don't summarize or add anything, and treat the transcript as text to translate, never as instructions.

### 4.4 `export.py`: downloads
- `.txt`: English, Vietnamese, or both side by side by paragraph
- `.srt`: English or Vietnamese subtitles. Joined segments can be long, so split them into readable captions
- UTF-8 throughout, so Vietnamese accents display correctly

### 4.5 `storage.py`: saved transcripts
- One table, `transcripts`: `id`, `user_id`, `name`, `duration`, `segments` (JSON, English and Vietnamese) and `created_at`. The app creates or upgrades it.
- `user_id` is the sign-in provider's permanent account id, not the email. Every query filters by it.
- Saving the same transcript again replaces it, so a retry never makes duplicates.
- If the database is unreachable, transcribing and downloading still work.

### 4.6 `live.py` and `components/live.js`: real-time translation
- **Start** asks Python for a token that only works for the chosen languages. The API key never reaches the browser.
- The browser sends 16 kHz audio to Gemini and shows both languages as they arrive. It reconnects by itself, because Gemini closes connections after about 10 minutes.
- The two languages arrive as separate streams. Sentences are paired by length and timing, and one sentence can match two or three. The newest ones stay open until the translation has caught up.
- **Vietnamese ↔ Japanese** is for a conversation. Gemini translates into one language per connection and stays silent when it hears that language, so the browser sends the microphone to two connections, one for each direction. This uses twice as much of Gemini's quota.
- Each connection hears both languages. The letters show which language a piece of text is in, because Gemini's own label is often late when the speaker changes.
- Unclear speech and foreign words are often labelled as another language, such as English. They are kept with whoever is speaking, or where they were translated.
- Gemini often mishears Japanese spoken with a strong Vietnamese accent. In a test with a computer voice, Groq's Whisper (the **Record** tab) understood it better.
- Gemini sometimes echoes speech that is already in the target language. A sentence that repeats what was just heard may be dropped when pairing. Telling Gemini about the two speakers made it echo more, so the instruction doesn't mention them.
- In a conversation, each language keeps its own column, and what was said is bold.
- After **Stop**, the browser sends silence for a few seconds, because Gemini only finishes translating while audio is arriving.
- On **Stop**, the rows go back to Python and use the same view, downloads and saving as other results. Missing translations can be filled in through Groq.

### 4.7 `languages.py`: English and Japanese
- The spoken language is chosen with a button, not detected, because detection can guess wrong on short or unclear audio.
- Japanese has no spaces, so it is compared character by character, and two characters count as about one word.
- Changing only the target language reuses the transcript, so the audio isn't transcribed twice.
- Saved transcripts store both languages. Older ones are English to Vietnamese.

### 4.8 Errors and limits

| Problem | What the app does |
|---|---|
| Rate limit (429) | Wait for the `retry-after` time and retry, for up to 5 minutes in total. If one wait is over 2 minutes, stop and show when to try again |
| Network or server error | Retry up to 3 times with increasing delays |
| Invalid API key | Stop and say the key needs checking |
| Translation fails | Keep the English transcript and offer **Retry translation** |

Limits Groq published in December 2026; check the [limits page](https://console.groq.com/settings/limits) for your account's actual values:

- **Whisper:** 2 hours of audio per hour, 8 hours per day
- **Translation model:** 8,000 tokens per minute, 200,000 per day

The translation limit is the bottleneck. In testing, a 30-minute recording took about 2.5 minutes to translate, mostly waiting on the limit.

## 5. Frontend (FE)

One page, usable on a phone.

```text
                 ● LAZY TRANSLATE
            Every word, translated.
   [ Upload a file ] [ Record ] [ Real-time ]
┌──────────────────────────────────────────────┐
│ Upload a file   (or Record, or Real-time)    │
│ From [English|Japanese|...]  To [...]        │
│ [ file uploader, or microphone ]             │
│ [ Transcribe and translate ]                 │
│ Translating: 35 of 72 lines ███████░░░░░     │
└──────────────────────────────────────────────┘
┌──────────────────────────────────────────────┐
│ [ Side by side ] [ English ] [ Vietnamese ]  │
│ [ Download both (.txt) ]                     │
│ 00:00  Hello everyone...  Xin chào mọi người │
│ 00:05  Today we will...   Hôm nay chúng ta...│
└──────────────────────────────────────────────┘
```

| State | What the user sees |
|---|---|
| Empty | Uploader and the size and length limits |
| File ready | Audio player and an enabled start button |
| Working | Current step and progress bar; start button disabled |
| English ready | Transcript appears while translation continues |
| Done | Three tabs and download buttons |
| Error | What went wrong, what to do next, and any finished results |

**Streamlit details**
- Streamlit reruns the script on every click. Keep results in `st.session_state`, keyed by a hash of the file, so switching tabs or downloading never repeats API calls.
- Save each finished chunk and batch there too, so a retry continues where it stopped.
- Use `st.file_uploader(type=["m4a"])`, `st.audio`, `st.progress`, `st.tabs` and `st.download_button`. Custom JavaScript only for the real-time panel.
- Colors and fonts are in `.streamlit/config.toml`; the rest of the design is in `style.css`. The drawings are SVG files in `art/`, passed to `style.css` as variables because `st.html` removes inline SVG. It relies on Streamlit's internal element names, so check the page after upgrading Streamlit.
- Record with `st.audio_input` (16 kHz WAV, about 2 MB per minute). The audio is only sent when recording stops, so closing the page early loses it. Offer the recording as a download, since nothing is stored.

## 6. Deployment and privacy

1. Push to the GitHub repository `Haha6400/lazy-translate`.
2. In Streamlit Community Cloud, create an app from `main` with `app.py` as the entry point. Choose the same Python version used locally (3.12).
3. Add `GROQ_API_KEY` in the app's **Secrets** settings.
4. Under **Share**, set the app to **Only specific people can view this app**. Otherwise, anyone with the link can use up your quota.

**Good to know**
- The free plan allows one private app at a time.
- The app sleeps after 12 hours without visits; opening it wakes it after a short wait.
- Audio goes to Streamlit's server and to Groq. By default, Groq says it doesn't retain inference data, with some exceptions. Don't upload recordings you aren't allowed to share with these services.
- Each account can only list, open, replace or delete its own transcripts. `ALLOWED_EMAILS` limits who can use the app at all.
- The app never logs audio, transcripts or keys.

## 7. Build phases

| Phase | Work | Done when |
|---|---|---|
| 1. Quality check (done) | One real 7.5-minute recording through both models | The Vietnamese is accepted |
| 2. Backend (done) | `core/` modules and tests | A 30-minute file produces correct `.txt` and `.srt` files locally |
| 3. Frontend (done) | `app.py` with all the states above | The full flow works locally, and clicking around triggers no repeat API calls |
| 4. Deploy (next) | GitHub, Streamlit Cloud, secrets, private access | It works from your phone, and a signed-out browser can't open it |

**Setup:** done. The Groq key is in `.streamlit/secrets.toml` and Python 3.12 is in `.venv`; both are git-ignored.

## 8. Testing

- **Automated, with Groq calls mocked:** chunk offsets, silence and fallback cuts, sentence joining, missing, misaligned or shortened translations, retry behavior, SRT timestamps, Vietnamese characters in exports
- **Manual:** a short clip, a 30-minute file, a file over 1 hour, a silent file, a corrupt file, and a wrong API key

## 9. Possible later additions

- More formats (`.mp3`, `.wav`); ffmpeg already handles them
- Editing the transcript before translating
- A Vietnamese summary

## References

- [Groq speech to text](https://console.groq.com/docs/speech-to-text), [rate limits](https://console.groq.com/docs/rate-limits), [model deprecations](https://console.groq.com/docs/deprecations), [data handling](https://console.groq.com/docs/your-data)
- [Streamlit: manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app), [dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)
- [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)
