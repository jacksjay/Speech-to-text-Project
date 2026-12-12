# STATUS: NEW - Streamlit front-end for the FastAPI speech service.
# Run:  streamlit run streamlit_app.py      (backend must be running: python run.py)
import mimetypes
import os
import time
import wave
from io import BytesIO
from pathlib import Path

import httpx
import streamlit as st
from dotenv import dotenv_values

# ----------------------------------------------------------------------------- config
MAX_CHARS = int(os.getenv("UI_MAX_CHARS", "1000"))  # keep in sync with MAX_TEXT_CHARS on the server
AUDIO_TYPES = ["wav", "mp3", "m4a", "flac", "ogg", "opus", "webm"]
STT_TIMEOUT_S, TTS_TIMEOUT_S = 180, 120
SAMPLE_TEXT = ("Welcome to Speech Studio. Type anything here and I will read it out loud. "
               "You can download the result as a WAV file.")

_env = dotenv_values(Path(__file__).parent / ".env")
DEFAULT_URL = os.getenv("API_BASE_URL") or f"http://127.0.0.1:{_env.get('PORT', '8000')}/api/v1"
DEFAULT_KEY = os.getenv("API_SECRET_KEY") or _env.get("API_SECRET_KEY") or ""

st.set_page_config(page_title="Speech Studio", page_icon="🎙️", layout="centered")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 880px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; margin-bottom: 1.2rem;
       background: linear-gradient(135deg, #6C5CE7 0%, #00B8D9 100%);}
.hero h1 {margin: 0; font-size: 1.9rem; color: #fff; padding: 0;}
.hero p {margin: .3rem 0 0; color: rgba(255,255,255,.9);}
.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"] {border-radius: 10px; padding: 8px 18px;}
.stButton > button, .stDownloadButton > button {
    width: 100%; border-radius: 12px; font-weight: 600; padding: .6rem 1rem;}
[data-testid="stMetric"] {background: rgba(127,127,127,.10); border: 1px solid rgba(127,127,127,.2);
    padding: .8rem 1rem; border-radius: 14px;}
.pill {display: inline-block; padding: .2rem .75rem; border-radius: 999px; font-size: .8rem; font-weight: 600;}
.pill.ok {background: rgba(46,204,113,.18); color: #2ecc71;}
.pill.warn {background: rgba(241,196,15,.18); color: #f1c40f;}
.pill.bad {background: rgba(231,76,60,.18); color: #e74c3c;}
footer, #MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- API client
class ApiError(Exception):
    """Message is already user-friendly."""


_STATUS_HELP = {
    401: "The API key was rejected. Make sure API_SECRET_KEY in .env matches the server's, then restart Streamlit.",
    413: "That file is too large for the server.",
    500: "The server hit an internal error. Check the server terminal for details.",
    503: "The server is busy or still loading. Try again in a few seconds.",
    504: "The server took too long. Try a shorter input.",
}


def _explain(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail")
    except Exception:
        detail = None
    if isinstance(detail, list):  # FastAPI validation errors
        detail = "; ".join(str(d.get("msg", "invalid input")) for d in detail)
    return _STATUS_HELP.get(resp.status_code) or detail or f"Unexpected server response ({resp.status_code})."


def call_api(base: str, key: str, path: str, timeout: float, **kwargs) -> httpx.Response:
    try:
        resp = httpx.post(f"{base.rstrip('/')}{path}", headers={"X-API-Key": key}, timeout=timeout, **kwargs)
    except httpx.ConnectError:
        raise ApiError("Cannot reach the backend. Is `python run.py` running? If you changed the port, set PORT or API_BASE_URL in .env.")
    except httpx.TimeoutException:
        raise ApiError("The request timed out.")
    except httpx.HTTPError as e:
        raise ApiError(f"Network error: {e}")
    if resp.status_code != 200:
        raise ApiError(_explain(resp))
    return resp


@st.cache_data(ttl=5, show_spinner=False)
def backend_status(base: str) -> str:
    try:
        r = httpx.get(f"{base.rstrip('/')}/ready", timeout=3)
        return "ready" if r.status_code == 200 else "loading"
    except httpx.HTTPError:
        return "offline"


def wav_seconds(data: bytes) -> float:
    try:
        with wave.open(BytesIO(data)) as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        return 0.0


# ----------------------------------------------------------------------------- connection (CHANGED)
# URL and key now come only from .env / environment variables, never from the browser.
base_url, api_key = DEFAULT_URL, DEFAULT_KEY
if not api_key:
    st.error("API_SECRET_KEY was not found. Add it to the `.env` file next to `streamlit_app.py` "
             "(same value the server uses) and restart Streamlit.")
    st.stop()

with st.sidebar:
    st.header("Status")
    state = backend_status(base_url)
    label, css = {"ready": ("Backend ready", "ok"), "loading": ("Backend loading", "warn"),
                  "offline": ("Backend offline", "bad")}[state]
    st.markdown(f'<span class="pill {css}">● {label}</span>', unsafe_allow_html=True)
    if st.button("Refresh status"):
        backend_status.clear()
        st.rerun()
    st.divider()
    st.caption("Speech → Text uses Whisper. Text → Speech uses an English voice model, "
               f"limited to {MAX_CHARS} characters per request.")

# ----------------------------------------------------------------------------- header
st.markdown('<div class="hero"><h1>🎙️ Speech Studio</h1>'
            '<p>Turn speech into text and text into speech.</p></div>', unsafe_allow_html=True)

tab_stt, tab_tts = st.tabs(["🎤  Speech → Text", "🔊  Text → Speech"])

# ----------------------------------------------------------------------------- STT
with tab_stt:
    mode = st.radio("Audio source", ["Record", "Upload"], horizontal=True, label_visibility="collapsed")
    audio = None
    if mode == "Record":
        rec = st.audio_input("Click the microphone, speak, then stop")
        if rec:
            audio = (rec.getvalue(), "recording.wav")
    else:
        up = st.file_uploader("Drop an audio file", type=AUDIO_TYPES)
        if up:
            st.audio(up.getvalue())
            audio = (up.getvalue(), up.name)

    if st.button("Transcribe", type="primary", key="btn_stt"):
        if audio is None:
            st.warning("Record or upload some audio first.")
        else:
            data, name = audio
            mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
            try:
                with st.spinner("Transcribing… the first request can take a little longer"):
                    t0 = time.perf_counter()
                    resp = call_api(base_url, api_key, "/stt", STT_TIMEOUT_S, files={"file": (name, data, mime)})
                    total = time.perf_counter() - t0
                body = resp.json()
                st.session_state["stt"] = {
                    "id": st.session_state.get("stt", {}).get("id", 0) + 1,
                    "text": body.get("text", ""), "language": body.get("language", "?"),
                    "server_s": body.get("processing_time_sec", 0.0), "total_s": total,
                }
            except ApiError as e:
                st.session_state.pop("stt", None)
                st.error(str(e))

    res = st.session_state.get("stt")
    if res:
        if not res["text"].strip():
            st.info("No speech was detected in this audio.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Language", res["language"].upper())
            c2.metric("Words", len(res["text"].split()))
            c3.metric("Server time", f"{res['server_s']:.1f}s")
            edited = st.text_area("Transcript (editable)", value=res["text"], height=220,
                                  key=f"stt_text_{res['id']}")
            st.download_button("⬇️ Download transcript (.txt)", data=edited.encode("utf-8"),
                               file_name="transcript.txt", mime="text/plain", key="dl_stt")

# ----------------------------------------------------------------------------- TTS
with tab_tts:
    def _insert_sample():
        st.session_state["tts_text"] = SAMPLE_TEXT

    text = st.text_area("Type or paste text", key="tts_text", max_chars=MAX_CHARS, height=200,
                        placeholder="Type something for me to say…")
    st.caption(f"{len(text)}/{MAX_CHARS} characters")
    left, right = st.columns([1, 2])
    left.button("Insert sample", on_click=_insert_sample, key="btn_sample")

    if right.button("Generate speech", type="primary", key="btn_tts"):
        if not text.strip():
            st.warning("Type some text first.")
        else:
            try:
                with st.spinner("Generating audio…"):
                    t0 = time.perf_counter()
                    resp = call_api(base_url, api_key, "/tts", TTS_TIMEOUT_S, json={"text": text})
                    total = time.perf_counter() - t0
                st.session_state["tts"] = {"audio": resp.content, "chars": len(text.strip()), "total_s": total}
            except ApiError as e:
                st.session_state.pop("tts", None)
                st.error(str(e))

    out = st.session_state.get("tts")
    if out:
        st.audio(out["audio"], format="audio/wav")
        c1, c2, c3 = st.columns(3)
        c1.metric("Audio length", f"{wav_seconds(out['audio']):.1f}s")
        c2.metric("Characters", out["chars"])
        c3.metric("Total time", f"{out['total_s']:.1f}s")
        st.download_button("⬇️ Download audio (.wav)", data=out["audio"],
                           file_name="speech.wav", mime="audio/wav", key="dl_tts")