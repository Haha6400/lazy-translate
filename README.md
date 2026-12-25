# Lazy Translate

Upload an `.m4a` file, record in the browser or translate live, and get a transcript with its translation, as text or subtitles.

Languages: English → Vietnamese, Japanese → Vietnamese, Japanese → English, Vietnamese → Japanese. Real-time translation can also follow a conversation in Vietnamese and Japanese, and translate each into the other.

## Run locally

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and ffmpeg (`brew install ffmpeg`).

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements-dev.txt
```

Create `.streamlit/secrets.toml` (git-ignored) with a [Groq API key](https://console.groq.com/keys):

```toml
GROQ_API_KEY = "your-key"
DATABASE_URL = "postgresql://..."   # optional, for saving transcripts
```

To save transcripts, create a free [Neon](https://neon.com) project, click **Connect** and copy the connection string. The app creates its own table. Saving also needs sign-in, below. Without them, everything else still works.

### Real-time translation

Create a key in [Google AI Studio](https://aistudio.google.com/apikey) and add it to the secrets, above `[auth]`:

```toml
GEMINI_API_KEY = "..."
```

The browser streams the microphone straight to Gemini with a short-lived token; the key stays on the server. On the free tier, Google may use the audio and text to improve its products.

### Sign-in with Google

Each account sees only its own saved transcripts.

1. In the [Google Cloud console](https://console.cloud.google.com/auth/clients), create a project and an OAuth client of type **Web application**.
2. Add these **Authorized redirect URIs**: `http://localhost:8501/oauth2callback` and `https://YOUR-APP.streamlit.app/oauth2callback`.
3. Add this to the secrets. Keep `[auth]` last, because in TOML every line below it belongs to it.

```toml
ALLOWED_EMAILS = ["you@gmail.com"]   # who may use the app; without it, any Google account can

[auth]
redirect_uri = "http://localhost:8501/oauth2callback"   # online: your streamlit.app address
cookie_secret = "a long random string"                  # openssl rand -hex 32
client_id = "..."
client_secret = "..."
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

```sh
.venv/bin/python -m streamlit run app.py   # start the app
node --test tests/live.test.mjs            # test the live transcript logic
.venv/bin/python -m pytest                 # run the tests; no Groq calls
TEST_DATABASE_URL=postgresql://... .venv/bin/python -m pytest   # also test storage, on a spare database
```

## Deploy

1. Push to GitHub, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) from `main` and `app.py`, with Python 3.12.
2. Paste all the secrets into the app's **Secrets**, with `redirect_uri` changed to the online address.
3. Control who can use your Groq quota: set `ALLOWED_EMAILS`, or under **Share** choose **Only specific people can view this app**.

Audio is sent to Streamlit's server and to Groq. Results are kept only in the browser session unless you click **Save**, which stores the text (never the audio) in your database.

See [PLAN.md](PLAN.md) for the design.
