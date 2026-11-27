import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Pairs of landmark indices that form the hand skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm edge
]


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model (one time, ~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


class HandTracker:
    """Finds up to `num_hands` hands in a BGR webcam frame and returns 21 landmarks per hand."""

    def __init__(self, num_hands=1):
        _ensure_model()
        self.num_hands = num_hands
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self._last_ts = 0

    def find_all(self, frame_bgr):
        """Return a list of detected hands (each a list of 21 landmarks), sorted left-to-right."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self.detector.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return []
        hands = list(result.hand_landmarks)
        if len(hands) > 1:
            hands.sort(key=lambda h: h[0].x)
        return hands

    def find(self, frame_bgr):
        """Return landmarks for the primary hand, or None if no hand is detected."""
        hands = self.find_all(frame_bgr)
        return hands[0] if hands else None

    def close(self):
        if hasattr(self.detector, "close"):
            self.detector.close()


def draw_hand(frame, landmarks):
    """Draw a single hand skeleton onto a BGR frame."""
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (19, 17, 28), 5)          # dark plum outline
        cv2.line(frame, pts[a], pts[b], (250, 139, 167), 2)       # lavender-violet line (BGR)
    for idx, p in enumerate(pts):
        cv2.circle(frame, p, 6, (19, 17, 28), -1)                 # dark plum outline
        dot_color = (238, 211, 34) if idx in (4, 8, 12, 16, 20) else (182, 114, 244)
        cv2.circle(frame, p, 4, dot_color, -1)                    # cyan fingertips / pink joints


def draw_hands(frame, hands):
    """Draw all detected hands onto a BGR frame."""
    for landmarks in hands:
        draw_hand(frame, landmarks)


def extract_features(landmarks):
    """Turn 21 hand landmarks into 63 position/size-independent features.

    1. Subtract the wrist point -> position independent.
    2. Divide by the largest absolute value -> hand-size/distance independent.
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    pts = pts - pts[0]
    scale = np.max(np.abs(pts))
    if scale > 0:
        pts = pts / scale
    return pts.flatten()


def extract_two_hand_features(hands):
    """Turn 1 or 2 hands into a fixed 126-feature vector (zero-padded if only 1 hand)."""
    feats = [extract_features(hands[0])] if hands else [np.zeros(63, dtype=np.float32)]
    if len(hands) > 1:
        feats.append(extract_features(hands[1]))
    else:
        feats.append(np.zeros(63, dtype=np.float32))
    return np.concatenate(feats)
