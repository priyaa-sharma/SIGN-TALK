import csv
import glob
import os

import numpy as np

from words_common import load_phrase_metadata

LETTER_GUIDES = {
    "A": "Closed fist with thumb resting straight up along the side of the index finger.",
    "B": "Four fingers straight up and together; thumb folded across the palm.",
    "C": "Fingers and thumb curved into a rounded C shape.",
    "D": "Index finger pointing straight up; thumb touches middle, ring, and pinky tips.",
    "E": "All four fingertips curled down onto the thumb tucked across the palm.",
    "F": "Thumb and index finger form a circle (OK shape); other three fingers extended up.",
    "G": "Index finger and thumb extended horizontally, pointing sideways.",
    "H": "Index and middle fingers extended together horizontally, pointing sideways.",
    "I": "Closed fist with only the pinky finger pointing straight up.",
    "J": "Pinky finger extended up; trace a J curve downward in the air.",
    "K": "Index and middle fingers in a V with the thumb resting between them.",
    "L": "Index finger up and thumb out at 90 degrees forming an L shape.",
    "M": "Thumb tucked under the first three fingers (index, middle, ring) folded down.",
    "N": "Thumb tucked under the first two fingers (index, middle) folded down.",
    "O": "All fingertips curved together to touch the thumb tip, forming an O.",
    "P": "K handshape tilted downward so the middle finger points down.",
    "Q": "G handshape (index and thumb) tilted downward pointing toward the floor.",
    "R": "Index and middle fingers crossed over each other pointing up.",
    "S": "Tight closed fist with the thumb wrapped across the front of the fingers.",
    "T": "Closed fist with the thumb tucked out between the index and middle fingers.",
    "U": "Index and middle fingers straight up and pressed together.",
    "V": "Index and middle fingers straight up and spread into a V (peace sign).",
    "W": "Index, middle, and ring fingers extended up and spread apart.",
    "X": "Closed fist with the index finger raised and bent into a hook.",
    "Y": "Thumb and pinky extended outward; middle three fingers folded down.",
    "Z": "Index finger pointing out; trace a Z shape in the air.",
    "0": "All fingertips touching thumb in a rounded O shape.",
    "1": "Index finger pointing straight up, palm facing forward or in.",
    "2": "Index and middle fingers extended in a V shape.",
    "3": "Thumb, index, and middle fingers extended upward.",
    "4": "Four fingers extended up and spread slightly; thumb folded across palm.",
    "5": "All five fingers spread wide open.",
    "6": "Thumb and pinky touching; index, middle, and ring fingers up.",
    "7": "Thumb and ring finger touching; other three fingers up.",
    "8": "Thumb and middle finger touching; other three fingers up.",
    "9": "Thumb and index finger touching (F shape); other three fingers up.",
    "SPACE": "Custom control sign recorded for inserting a space between words.",
    "DEL": "Custom control sign recorded for deleting the last character.",
    "CLEAR": "Custom control sign recorded for clearing the whole sentence.",
    "SPEAK": "Custom control sign recorded for speaking the full sentence aloud.",
}

_STATIC_POSE_CACHE = {}


def get_guide_entries(model=None, word_model=None, words_dir="data/words"):
    """Build sorted guide entries for all trained static signs and dynamic phrases."""
    meta = load_phrase_metadata()
    entries = []

    word_labels = set()
    if word_model is not None:
        word_labels.update(str(c) for c in word_model.classes_ if str(c) != "NONE")
    if os.path.isdir(words_dir):
        for name in os.listdir(words_dir):
            folder = os.path.join(words_dir, name)
            if name != "NONE" and os.path.isdir(folder) and glob.glob(os.path.join(folder, "*.npy")):
                word_labels.add(name)

    for label in sorted(word_labels):
        info = meta.get(label, {})
        display = info.get("en", label)
        hi = info.get("hi", "")
        hint = info.get("hint", f"Perform the 2-second movement sign for {display}.")
        folder = os.path.join(words_dir, label)
        clips = len(glob.glob(os.path.join(folder, "*.npy"))) if os.path.isdir(folder) else 0
        entries.append({
            "key": label,
            "kind": "phrase",
            "display": display,
            "hi": hi,
            "guide": hint,
            "clips": clips,
        })

    static_labels = [str(c) for c in model.classes_] if model is not None else list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for label in static_labels:
        entries.append({
            "key": label,
            "kind": "letter",
            "display": label,
            "hi": "",
            "guide": LETTER_GUIDES.get(label, f"Hold the static hand sign for {label} for 1 second."),
            "clips": None,
        })

    return entries


def _ensure_static_cache(csv_path="data/dataset.csv"):
    if _STATIC_POSE_CACHE or not os.path.exists(csv_path):
        return
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return
        for row in reader:
            if not row:
                continue
            label = row[0]
            if label not in _STATIC_POSE_CACHE and len(row) >= 64:
                pts = np.array([float(v) for v in row[1:64]], dtype=np.float32).reshape(21, 3)
                _STATIC_POSE_CACHE[label] = pts


def load_sample_sequence(kind, key, csv_path="data/dataset.csv", words_dir="data/words"):
    """Return a list of (21, 3) normalized landmark frames for preview rendering."""
    if kind == "letter":
        _ensure_static_cache(csv_path)
        pts = _STATIC_POSE_CACHE.get(key)
        return [pts] if pts is not None else []

    folder = os.path.join(words_dir, key)
    files = sorted(glob.glob(os.path.join(folder, "*.npy")))
    if not files:
        return []
    seq = np.load(files[len(files) // 2])
    frames = []
    for row in seq:
        pts = row[:63].reshape(21, 3).copy()
        # Apply mild wrist translation from recorded wrist_xy so motion shows clearly
        if seq.shape[1] >= 65:
            dx = (row[63] - seq[0, 63]) * 1.8
            dy = (row[64] - seq[0, 64]) * 1.8
            pts[:, 0] += dx
            pts[:, 1] += dy
        frames.append(pts)
    return frames
