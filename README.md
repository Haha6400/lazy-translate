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
```

```sh
.venv/bin/python -m streamlit run app.py   # start the app
.venv/bin/python -m pytest                 # run the tests; no Groq calls
```

## Deploy

1. Push to GitHub, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) from `main` and `app.py`, with Python 3.12.
2. Paste the `GROQ_API_KEY` line into the app's **Secrets**.
3. Under **Share**, choose **Only specific people can view this app**. Otherwise anyone with the link can use your Groq quota.

Audio is sent to Streamlit's server and to Groq. Results are kept only in the browser session, so download them before closing the tab.

See [PLAN.md](PLAN.md) for the design.
