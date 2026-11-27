import os
import random
import time
from collections import Counter, deque

import joblib
import numpy as np

from autocorrect import (autocorrect_token, get_active_token,
                         replace_active_token, suggest_words)
from utils import extract_features, extract_two_hand_features
from voice import get_language, set_language, speak, speak_label
from words_common import (CLIP_SECONDS, frame_features, get_display_text,
                          sequence_to_vector, two_hand_frame_features)

CONTROL_LABELS = {"SPACE", "DEL", "CLEAR", "SPEAK"}


class SignRecognizer:
    """Unified state machine for static signs, dynamic word sequences, and sentence building."""

    def __init__(self, model_path="model.pkl", words_model_path="words_model.pkl"):
        self.model_path = model_path
        self.words_model_path = words_model_path

        self.auto_conf = 0.75
        self.need_agree = 2
        self.check_every = 0.4
        self.cooldown = 2.0
        self.hold_seconds = 1.0
        self.min_conf = 0.70

        self.mode = "auto"           # 'auto', 'letters', 'words'
        self.speak_mode = "live"     # 'live', 'sentence'
        self.auto_correct = True

        self.sentence = ""
        self.window = deque(maxlen=12)
        self.current = None
        self.since = time.time()
        self.added = False

        self.buf = deque()
        self.last_check = 0.0
        self.last_auto_label = None
        self.auto_streak = 0
        self.cooldown_until = 0.0
        self.letters_paused_until = 0.0
        self.word_note = ""
        self.note_until = 0.0

        self.model = None
        self.word_model = None
        self.auto_ok = False
        self.static_two_hands = False
        self.words_two_hands = False
        self.reload_models()

    @property
    def needs_two_hands(self):
        return self.static_two_hands or self.words_two_hands

    def reload_models(self):
        """Load or reload trained static and dynamic models from disk."""
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
            self.static_two_hands = getattr(self.model, "n_features_in_", 63) == 126
        else:
            self.model = None
            self.static_two_hands = False

        if os.path.exists(self.words_model_path):
            self.word_model = joblib.load(self.words_model_path)
            self.word_model.n_jobs = 1
            self.auto_ok = "NONE" in self.word_model.classes_
            self.words_two_hands = getattr(self.word_model, "n_features_in_", 2010) > 3000
        else:
            self.word_model = None
            self.auto_ok = False
            self.words_two_hands = False

    def set_mode(self, mode):
        if mode in ("auto", "letters", "words"):
            self.mode = mode
            self.window.clear()
            self.buf.clear()
            self.current, self.since, self.added = None, time.time(), False
            self.last_auto_label, self.auto_streak = None, 0

    def reset_sentence(self):
        self.sentence = ""

    def backspace(self):
        if self.sentence:
            self.sentence = self.sentence[:-1]

    def add_space(self):
        if self.auto_correct:
            token = get_active_token(self.sentence)
            if token:
                corrected = autocorrect_token(token)
                if corrected != token:
                    self.sentence = replace_active_token(self.sentence, corrected, append_space=False)
        if self.speak_mode == "sentence":
            last_word = get_active_token(self.sentence)
            if last_word:
                speak(last_word)
        if self.sentence and not self.sentence.endswith(" "):
            self.sentence += " "

    def speak_full_sentence(self):
        text = self.sentence.strip()
        if text:
            speak(text)
        return text

    def apply_word_suggestion(self, word):
        self.sentence = replace_active_token(self.sentence, word, append_space=True)
        if self.speak_mode in ("live", "sentence"):
            speak(word)

    def get_suggestions(self, limit=3):
        token = get_active_token(self.sentence)
        return suggest_words(token, limit=limit) if token else []

    def _handle_word_detection(self, label, prob, now):
        lang = get_language()
        display_en = get_display_text(label, "en")
        if self.sentence and not self.sentence.endswith(" "):
            self.sentence += " "
        self.sentence += display_en + " "
        spoken = speak_label(label, lang=lang)
        self.word_note = f"Word: {display_en} ({prob:.0%})"
        if spoken != display_en:
            self.word_note += f" -> {spoken}"
        self.note_until = now + 2.8
        self.cooldown_until = self.letters_paused_until = now + self.cooldown
        self.buf.clear()
        return label

    def _handle_static_commit(self, label):
        if label == "SPACE":
            self.add_space()
        elif label == "DEL":
            self.backspace()
        elif label == "CLEAR":
            self.reset_sentence()
        elif label == "SPEAK":
            self.speak_full_sentence()
        else:
            self.sentence += label if len(label) == 1 else f" {label} "
            if self.speak_mode == "live":
                speak_label(label)

    def process(self, hands, now=None):
        """Process detected hands for one frame and return structured UI state."""
        if now is None:
            now = time.time()

        # 1. Dynamic word sequence buffering and inference
        detected_word = None
        if self.mode in ("auto", "words") and self.auto_ok:
            if hands:
                feat = two_hand_frame_features(hands) if self.words_two_hands else frame_features(hands[0])
            else:
                feat = None
            self.buf.append((now, feat))
            while self.buf and now - self.buf[0][0] > CLIP_SECONDS:
                self.buf.popleft()

            if (
                now >= self.cooldown_until
                and now - self.last_check >= self.check_every
                and len(self.buf) > 15
                and self.buf[-1][0] - self.buf[0][0] >= 1.5
            ):
                self.last_check = now
                from words_common import clip_to_sequence
                seq = clip_to_sequence([f for _, f in self.buf])
                if seq is None:
                    self.last_auto_label, self.auto_streak = None, 0
                else:
                    probs = self.word_model.predict_proba([sequence_to_vector(seq)])[0]
                    i = int(np.argmax(probs))
                    label, p = str(self.word_model.classes_[i]), float(probs[i])
                    if label != "NONE" and p >= 0.5:
                        self.letters_paused_until = now + 1.2
                    if label != "NONE" and p >= self.auto_conf:
                        if label == self.last_auto_label:
                            self.auto_streak += 1
                        else:
                            self.last_auto_label, self.auto_streak = label, 1
                        if self.auto_streak >= self.need_agree:
                            detected_word = self._handle_word_detection(label, p, now)
                            self.last_auto_label, self.auto_streak = None, 0
                    else:
                        self.last_auto_label, self.auto_streak = None, 0
        else:
            self.buf.clear()

        # 2. Static sign inference
        pred, conf, top3 = None, 0.0, []
        committed_static = None
        if self.mode in ("auto", "letters") and self.model is not None:
            if hands:
                feats = extract_two_hand_features(hands) if self.static_two_hands else extract_features(hands[0])
                probs = self.model.predict_proba([feats])[0]
                order = np.argsort(probs)[::-1][:3]
                top3 = [(str(self.model.classes_[idx]), float(probs[idx])) for idx in order]
                best_label, best_prob = top3[0]
                if best_prob >= self.min_conf:
                    pred, conf = best_label, best_prob
                self.window.append(pred)
            else:
                self.window.clear()

            stable = Counter(self.window).most_common(1)[0][0] if self.window else None
            if self.mode == "auto" and now < self.letters_paused_until:
                self.current, self.since, self.added = stable, now, False
            elif stable != self.current:
                self.current, self.since, self.added = stable, now, False
            elif self.current and not self.added and (now - self.since) >= self.hold_seconds:
                self._handle_static_commit(self.current)
                committed_static = self.current
                self.added = True

            if self.current and not self.added and now >= self.letters_paused_until:
                hold_progress = min(1.0, max(0.0, (now - self.since) / self.hold_seconds))
            elif self.added and self.current:
                hold_progress = 1.0
            else:
                hold_progress = 0.0
        else:
            hold_progress = 0.0

        # 3. Status line
        if now < self.note_until:
            status = self.word_note
        elif self.mode == "words" and not self.auto_ok:
            status = "Words model unavailable or missing NONE clips"
        elif self.auto_ok:
            status = f"Output: {pred or '-'} ({conf:.0%})"
        elif self.word_model is None:
            status = f"Output: {pred or '-'} ({conf:.0%}) | run train_words.py"
        else:
            status = f"Output: {pred or '-'} ({conf:.0%}) | record NONE clips"

        return {
            "status": status,
            "pred": pred,
            "conf": conf,
            "top3": top3,
            "hold_progress": hold_progress,
            "sentence": self.sentence,
            "suggestions": self.get_suggestions(),
            "detected_word": detected_word,
            "committed_static": committed_static,
        }


class PracticeSession:
    """Interactive Practice / Quiz tracker for letters and phrases."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.category = "mixed"   # 'mixed', 'letters', 'phrases'
        self.target = None
        self.target_kind = "letter"
        self.attempts = 0
        self.correct = 0
        self.streak = 0
        self.feedback = "Show the prompted sign to score!"
        self.next_prompt()

    def _pool(self):
        letters = []
        if self.recognizer.model is not None:
            letters = [
                ("letter", str(c))
                for c in self.recognizer.model.classes_
                if str(c) not in CONTROL_LABELS
            ]
        phrases = []
        if self.recognizer.word_model is not None:
            phrases = [
                ("phrase", str(c))
                for c in self.recognizer.word_model.classes_
                if str(c) != "NONE"
            ]
        if self.category == "letters" and letters:
            return letters
        if self.category == "phrases" and phrases:
            return phrases
        return letters + phrases

    def next_prompt(self, skip=False):
        if skip and self.target is not None:
            self.attempts += 1
            self.streak = 0
            self.feedback = f"Skipped {self.display_target()}. Try the next sign!"
        pool = self._pool()
        if not pool:
            self.target = None
            return
        candidates = [item for item in pool if item[1] != self.target] or pool
        self.target_kind, self.target = random.choice(candidates)

    def display_target(self):
        if not self.target:
            return "-"
        return get_display_text(self.target, "en")

    def check(self, result):
        if not self.target:
            return False
        matched = (
            (self.target_kind == "phrase" and result["detected_word"] == self.target)
            or (self.target_kind == "letter" and result["committed_static"] == self.target)
        )
        if matched:
            self.attempts += 1
            self.correct += 1
            self.streak += 1
            self.feedback = f"Correct! Signed {self.display_target()} (Streak: {self.streak})"
            self.next_prompt(skip=False)
            return True
        return False

    def accuracy(self):
        return (self.correct / self.attempts * 100.0) if self.attempts else 0.0
