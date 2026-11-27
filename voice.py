import asyncio
import ctypes
import hashlib
import os
import queue
import threading

from words_common import get_display_text

LANGUAGES = {
    "en": ("English", "en-US-AriaNeural"),
    "hi": ("Hindi", "hi-IN-SwaraNeural"),
    "es": ("Spanish", "es-ES-ElviraNeural"),
    "fr": ("French", "fr-FR-DeniseNeural"),
}

VOICE = LANGUAGES["en"][1]
_current_lang = "en"
_muted = False
_lock = threading.Lock()

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

_q = queue.Queue()
_fallback_engine = None


def set_language(lang_code):
    """Switch active TTS language ('en', 'hi', 'es', 'fr')."""
    global _current_lang, VOICE
    if lang_code in LANGUAGES:
        with _lock:
            _current_lang = lang_code
            VOICE = LANGUAGES[lang_code][1]


def get_language():
    with _lock:
        return _current_lang


def set_muted(muted):
    global _muted
    with _lock:
        _muted = bool(muted)


def is_muted():
    with _lock:
        return _muted


def _make_mp3(text, voice_name):
    name = hashlib.md5((voice_name + "|" + text).encode("utf-8")).hexdigest() + ".mp3"
    path = os.path.join(CACHE_DIR, name)
    if not os.path.exists(path):
        import edge_tts

        async def run():
            await edge_tts.Communicate(text, voice_name).save(path)

        asyncio.run(run())
    return path


def _play_mp3(path):
    mci = ctypes.windll.winmm.mciSendStringW
    mci("close vc", None, 0, 0)
    mci(f'open "{path}" type mpegvideo alias vc', None, 0, 0)
    mci("play vc wait", None, 0, 0)
    mci("close vc", None, 0, 0)


def _basic_voice(text):
    global _fallback_engine
    try:
        if _fallback_engine is None:
            import pyttsx3
            _fallback_engine = pyttsx3.init()
        _fallback_engine.say(text)
        _fallback_engine.runAndWait()
    except Exception as e:
        print("Voice not available:", e)


def _worker():
    while True:
        text, voice_name = _q.get()
        try:
            _play_mp3(_make_mp3(text, voice_name))
        except Exception as e:
            print("AI voice failed, using basic voice:", e)
            _basic_voice(text)


threading.Thread(target=_worker, daemon=True).start()


def speak(text, lang=None):
    """Say the text out loud using the selected language's neural voice."""
    if not text or not text.strip() or is_muted():
        return
    with _lock:
        active_lang = lang if lang in LANGUAGES else _current_lang
        voice_name = LANGUAGES[active_lang][1]
    while not _q.empty():
        try:
            _q.get_nowait()
        except queue.Empty:
            break
    _q.put((text.strip(), voice_name))


def speak_label(label, lang=None):
    """Translate a sign label if available and speak it in the active language."""
    active_lang = lang if lang in LANGUAGES else get_language()
    text = get_display_text(label, active_lang)
    speak(text, lang=active_lang)
    return text
