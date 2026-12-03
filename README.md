# Lazy Translate

Upload an English `.m4a` file, or record in the browser, and get the English transcript and a Vietnamese translation, as text or subtitles.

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

To save transcripts, create a free [Neon](https://neon.com) project, click **Connect** and copy the connection string. The app creates its own table. Without `DATABASE_URL`, everything else still works.

```sh
.venv/bin/python -m streamlit run app.py   # start the app
.venv/bin/python -m pytest                 # run the tests; no Groq calls
TEST_DATABASE_URL=postgresql://... .venv/bin/python -m pytest   # also test storage, on a spare database
```

## Deploy

1. Push to GitHub, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) from `main` and `app.py`, with Python 3.12.
2. Paste the `GROQ_API_KEY` and `DATABASE_URL` lines into the app's **Secrets**.
3. Under **Share**, choose **Only specific people can view this app**. Otherwise anyone with the link can use your Groq quota **and read or delete your saved transcripts**.

Audio is sent to Streamlit's server and to Groq. Results are kept only in the browser session unless you click **Save**, which stores the text (never the audio) in your database.

See [PLAN.md](PLAN.md) for the design.
