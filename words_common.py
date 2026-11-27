import json
import os
import numpy as np

SEQ_LEN = 30            # every clip is squeezed to 30 frames
CLIP_SECONDS = 2.0      # how long you sign for
COUNTDOWN = 2.0         # get-ready time before each clip

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PHRASES_PATH = os.path.join(BASE_DIR, "data", "phrases.json")

DEFAULT_WORD_DISPLAY = {
    "THANKYOU": "THANK YOU",
    "ILOVEYOU": "I LOVE YOU",
    "GOODMORNING": "GOOD MORNING",
    "GOODNIGHT": "GOOD NIGHT",
    "HOWAREYOU": "HOW ARE YOU",
    "EXCUSEME": "EXCUSE ME",
    "NICETOMEETYOU": "NICE TO MEET YOU",
}


def load_phrase_metadata():
    """Load display text and multilingual translations from data/phrases.json."""
    if os.path.exists(PHRASES_PATH):
        try:
            with open(PHRASES_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _build_word_display():
    display = dict(DEFAULT_WORD_DISPLAY)
    meta = load_phrase_metadata()
    for label, entry in meta.items():
        if isinstance(entry, dict) and entry.get("en"):
            display[label] = entry["en"]
    return display


WORD_DISPLAY = _build_word_display()


def refresh_word_display():
    """Reload WORD_DISPLAY from data/phrases.json in place."""
    WORD_DISPLAY.clear()
    WORD_DISPLAY.update(_build_word_display())


def get_display_text(label, lang="en"):
    """Return display/spoken text for a word label in the requested language."""
    meta = load_phrase_metadata()
    entry = meta.get(label)
    if isinstance(entry, dict):
        if lang in entry and entry[lang]:
            return entry[lang]
        if entry.get("en"):
            return entry["en"]
    return WORD_DISPLAY.get(label, label)


def save_phrase_metadata(label, en_text=None, hi_text=None, es_text=None, fr_text=None):
    """Save or update phrase display text and translations in data/phrases.json."""
    os.makedirs(os.path.dirname(PHRASES_PATH), exist_ok=True)
    meta = load_phrase_metadata()
    entry = meta.get(label, {})
    if en_text:
        entry["en"] = en_text.strip()
    elif "en" not in entry:
        entry["en"] = WORD_DISPLAY.get(label, label)
    if hi_text:
        entry["hi"] = hi_text.strip()
    if es_text:
        entry["es"] = es_text.strip()
    if fr_text:
        entry["fr"] = fr_text.strip()
    meta[label] = entry
    with open(PHRASES_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    refresh_word_display()


def frame_features(landmarks):
    """Extract 65 features (63 normalized xyz + 2 wrist xy) for a single hand."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist_xy = pts[0, :2].copy()
    pts = pts - pts[0]
    scale = np.max(np.abs(pts))
    if scale > 0:
        pts = pts / scale
    return np.concatenate([pts.flatten(), wrist_xy])


def two_hand_frame_features(hands):
    """Extract 130 features (two hands x 65 features, zero-padded if 1 hand)."""
    f0 = frame_features(hands[0]) if hands else np.zeros(65, dtype=np.float32)
    f1 = frame_features(hands[1]) if len(hands) > 1 else np.zeros(65, dtype=np.float32)
    return np.concatenate([f0, f1])


def clip_to_sequence(frames):
    """Resample a variable-length clip into a fixed SEQ_LEN sequence."""
    valid = np.array([i for i, f in enumerate(frames) if f is not None])
    if len(frames) < 10 or len(valid) < 0.5 * len(frames):
        return None
    filled = []
    for i in range(len(frames)):
        j = valid[np.argmin(np.abs(valid - i))]   # nearest frame with a hand
        filled.append(frames[j])
    filled = np.array(filled)
    pick = np.linspace(0, len(filled) - 1, SEQ_LEN).round().astype(int)
    return filled[pick]


def sequence_to_vector(seq):
    """Flatten sequence and append wrist trajectory relative to start of clip."""
    if seq.shape[1] == 130:
        wrist_move_0 = seq[:, 63:65] - seq[0, 63:65]
        wrist_move_1 = seq[:, 128:130] - seq[0, 128:130]
        return np.concatenate([seq.flatten(), wrist_move_0.flatten(), wrist_move_1.flatten()])
    wrist_move = seq[:, 63:65] - seq[0, 63:65]
    return np.concatenate([seq.flatten(), wrist_move.flatten()])


def _resample_sequence(seq, speed):
    """Time-stretch or compress a sequence by `speed` and resample back to SEQ_LEN."""
    n = len(seq)
    center = (n - 1) / 2.0
    span = (n - 1) / speed
    idx = np.clip(np.linspace(center - span / 2, center + span / 2, SEQ_LEN), 0, n - 1)
    lo = np.floor(idx).astype(int)
    hi = np.ceil(idx).astype(int)
    frac = (idx - lo)[:, None]
    return seq[lo] * (1.0 - frac) + seq[hi] * frac


def _mirror_sequence(seq):
    """Mirror x coordinates horizontally (supports opposite-handed signers)."""
    out = seq.copy()
    if out.shape[1] == 65:
        out[:, 0:63:3] *= -1.0
        out[:, 63] = 1.0 - out[:, 63]
    elif out.shape[1] == 130:
        # Swap hand slots when mirroring so left-to-right ordering stays consistent
        h0 = out[:, :65].copy()
        h1 = out[:, 65:].copy()
        for h in (h0, h1):
            if np.any(h):
                h[:, 0:63:3] *= -1.0
                h[:, 63] = 1.0 - h[:, 63]
        out = np.concatenate([h1, h0], axis=1)
    return out


def augment_sequence(seq, rng, mirror=False):
    """Generate realistic augmented variants of a training sequence."""
    variants = []
    # Speed variations + mild landmark noise
    for speed in (0.85, 1.15):
        warped = _resample_sequence(seq, speed)
        noise = rng.normal(0.0, 0.012, size=warped.shape).astype(np.float32)
        variants.append(warped + noise)
    # Mild spatial jitter on original timing
    variants.append(seq + rng.normal(0.0, 0.015, size=seq.shape).astype(np.float32))
    if mirror:
        variants.append(_mirror_sequence(seq))
    return variants
