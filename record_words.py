import argparse
import math
import os
import time

import cv2
import numpy as np
from utils import HandTracker, draw_hands
from words_common import (CLIP_SECONDS, COUNTDOWN, clip_to_sequence,
                          frame_features, load_phrase_metadata,
                          two_hand_frame_features)

PRESETS = {
    "default": ["HELLO", "THANKYOU", "SORRY", "PLEASE", "ILOVEYOU", "NONE"],
    "common": [
        "YES", "NO", "GOOD", "FINE", "WATER", "WHO",
        "WHERE", "YOU", "CALL", "COME", "LISTEN", "BYE", "NONE",
    ],
    "twohands": ["HELP", "HOWAREYOU", "GOODMORNING", "FRIEND", "NONE"],
}

TARGET_CLIPS = 30

parser = argparse.ArgumentParser(description="Record 2-second dynamic word/phrase clips.")
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--labels", nargs="+", help="Word labels to record.")
group.add_argument("--preset", choices=sorted(PRESETS.keys()), help="Quick phrase preset.")
parser.add_argument("--out", default="data/words")
parser.add_argument("--two-hands", action="store_true", help="Record 130 two-hand features per frame.")
args = parser.parse_args()

labels = args.labels if args.labels else PRESETS[args.preset]
phrase_meta = load_phrase_metadata()


def count_clips(label):
    folder = os.path.join(args.out, label)
    return len(os.listdir(folder)) if os.path.isdir(folder) else 0


counts = {l: count_clips(l) for l in labels}
tracker = HandTracker(num_hands=2 if args.two_hands else 1)
cap = cv2.VideoCapture(0)
# Start on the first label that still needs clips if resuming
idx = next((i for i, l in enumerate(labels) if counts[l] < TARGET_CLIPS), 0)
state, t0, frames, note = "idle", 0.0, [], ""

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    hands = tracker.find_all(frame)
    if hands:
        draw_hands(frame, hands)
    now = time.time()
    label = labels[idx]
    hint = phrase_meta.get(label, {}).get("hint", "")
    if label == "NONE" and not hint:
        hint = "Hold letters, rest, wave, or move casually between signs"

    if state == "countdown":
        left = COUNTDOWN - (now - t0)
        note = f"Get ready... {math.ceil(max(left, 0))}"
        if left <= 0:
            state, t0, frames = "recording", now, []
    elif state == "recording":
        if hands:
            feat = two_hand_frame_features(hands) if args.two_hands else frame_features(hands[0])
        else:
            feat = None
        frames.append(feat)
        note = f"GO! sign now ({max(0.0, CLIP_SECONDS - (now - t0)):.1f}s)"
        if now - t0 >= CLIP_SECONDS:
            seq = clip_to_sequence(frames)
            if seq is None:
                note = "Hand not seen enough - not saved, try again"
            else:
                folder = os.path.join(args.out, label)
                os.makedirs(folder, exist_ok=True)
                np.save(os.path.join(folder, f"{int(now * 1000)}.npy"), seq)
                counts[label] += 1
                note = "Saved!"
            state = "idle"

    color = (0, 0, 255) if state == "recording" else (0, 200, 0)
    cv2.putText(frame, f"[{idx + 1}/{len(labels)}] {label}  (clips: {counts[label]}/{TARGET_CLIPS})", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    if hint:
        cv2.putText(frame, f"Sign: {hint}", (10, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 225, 130), 2)
    cv2.putText(frame, note or "R: record | N/P: next/prev | Q: quit", (10, 102),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
    cv2.imshow("Record words", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r") and state == "idle":
        state, t0, note = "countdown", now, ""
    elif key == ord("n") and state == "idle":
        idx, note = (idx + 1) % len(labels), ""
    elif key == ord("p") and state == "idle":
        idx, note = (idx - 1) % len(labels), ""

cap.release()
tracker.close()
cv2.destroyAllWindows()
print("Clips per word:", counts)
