import argparse
import csv
import math
import os
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from recognizer import PracticeSession, SignRecognizer
from sign_guide import get_guide_entries, load_sample_sequence
from train import train_letters_model
from train_words import train_words_model
from utils import (HAND_CONNECTIONS, HandTracker, draw_hands, extract_features,
                   extract_two_hand_features)
from voice import LANGUAGES, is_muted, set_language, set_muted, speak
from words_common import (CLIP_SECONDS, COUNTDOWN, clip_to_sequence,
                          frame_features, load_phrase_metadata,
                          save_phrase_metadata, two_hand_frame_features)

APP_NAME = "SignTalk"
TITLE_FONT = [r"C:\Windows\Fonts\SegUIVar.ttf", r"C:\Windows\Fonts\seguisb.ttf", "arial.ttf"]
BODY_FONT = [r"C:\Windows\Fonts\SegUIVar.ttf", r"C:\Windows\Fonts\segoeui.ttf", "arial.ttf"]
HEADER = (217, 119, 155)
STATUS_BOX = (184, 90, 125)
SENTENCE_BOX = (253, 232, 239)
BOX_OUTLINE = (217, 119, 155)
ACCENT = (217, 119, 155)
TEXT = (255, 245, 249)
HINT_TEXT = (143, 61, 94)
TITLE_COLOR = (255, 247, 250)


def load_font(paths, size):
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


F_TITLE = load_font(TITLE_FONT, 36)
F_STATUS = load_font(BODY_FONT, 20)
F_SENT = load_font(BODY_FONT, 28)


def fit_text(draw, text, font, max_w):
    """If the text is too long, keep only its latest part."""
    text = text.strip()
    while text and draw.textlength(text, font=font) > max_w:
        text = text[1:]
    return text


def render_ui(frame, status, sentence, hold_progress=0.0, show_chrome=True):
    """Render header, status, hold progress bar, and optional sentence box over video."""
    H, W = frame.shape[:2]
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    if show_chrome:
        od.rectangle([0, 0, W, 54], fill=HEADER + (235,))

    status_fit = fit_text(od, status, F_STATUS, W - 60)
    pw = max(240, od.textlength(status_fit, font=F_STATUS) + 44)
    y_top = 70 if show_chrome else 16
    od.rectangle([W / 2 - pw / 2, y_top, W / 2 + pw / 2, y_top + 38], fill=STATUS_BOX + (230,))

    # Hold progress bar just beneath status pill
    if hold_progress > 0.0:
        bar_w = pw - 8
        bar_x0 = W / 2 - bar_w / 2
        bar_y0 = y_top + 41
        od.rectangle([bar_x0, bar_y0, bar_x0 + bar_w, bar_y0 + 7], fill=(94, 35, 60, 220))
        fill_color = (255, 245, 249, 240) if hold_progress >= 0.99 else (244, 143, 177, 240)
        od.rectangle([bar_x0, bar_y0, bar_x0 + bar_w * hold_progress, bar_y0 + 7], fill=fill_color)

    if show_chrome:
        shown = fit_text(od, sentence, F_SENT, W - 100)
        hint = not shown
        if hint:
            shown = "your sentence appears here"
        tw = od.textlength(shown, font=F_STATUS if hint else F_SENT) + 50
        od.rectangle([W / 2 - tw / 2, H - 88, W / 2 + tw / 2, H - 24],
                     fill=SENTENCE_BOX + (240,), outline=BOX_OUTLINE + (255,), width=3)

    img = Image.alpha_composite(img, overlay)
    d = ImageDraw.Draw(img)
    if show_chrome:
        d.text((W / 2, 27), APP_NAME, font=F_TITLE, fill=TITLE_COLOR, anchor="mm")
    d.text((W / 2, y_top + 19), status_fit, font=F_STATUS, fill=TEXT, anchor="mm")
    if show_chrome:
        if hint:
            d.text((W / 2, H - 56), shown, font=F_STATUS, fill=HINT_TEXT, anchor="mm")
        else:
            d.text((W / 2, H - 56), shown, font=F_SENT, fill=(74, 25, 44), anchor="mm")
        d.rectangle([0, 0, W - 1, H - 1], outline=ACCENT, width=6)
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def run_opencv_overlay():
    """Lightweight OpenCV window mode (with hold bar and keyboard shortcuts)."""
    rec = SignRecognizer()
    tracker = HandTracker(num_hands=2 if rec.needs_two_hands else 1)
    cap = cv2.VideoCapture(0)
    modes = ["auto", "letters", "words"]
    langs = list(LANGUAGES.keys())

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hands = tracker.find_all(frame)
        if hands:
            draw_hands(frame, hands)

        res = rec.process(hands)
        frame = render_ui(frame, res["status"], res["sentence"], res["hold_progress"], show_chrome=True)
        cv2.imshow(APP_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            rec.reset_sentence()
        elif key == ord("s"):
            rec.speak_full_sentence()
        elif key == ord("m"):
            rec.set_mode(modes[(modes.index(rec.mode) + 1) % len(modes)])
        elif key == ord("l"):
            from voice import get_language
            nxt = langs[(langs.index(get_language()) + 1) % len(langs)]
            set_language(nxt)
        elif key == 8:  # Backspace
            rec.backspace()

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


class SignTalkGUI:
    """Full interactive Tkinter dashboard for SignTalk."""

    BG = "#FDE8EF"
    CARD = "#FCE0EA"
    CARD_ALT = "#F7C6D7"
    LEFT_CARD = "#CE7698"
    LEFT_DARK = "#B85A7D"
    ACCENT = "#D9779B"
    ACCENT_DARK = "#9D3C63"
    ACCENT_HOVER = "#C45E84"
    FG = "#4A192C"
    LIGHT_FG = "#FFF7FA"
    MUTED = "#7D3B56"
    GREEN = "#BE185D"
    AMBER = "#9D174D"

    def __init__(self, root):
        self.root = root
        self.root.title("SignTalk — Sign Language Interpreter Dashboard")
        self.root.geometry("1220x760")
        self.root.minsize(1040, 680)
        self.root.configure(bg=self.BG)

        self.rec = SignRecognizer()
        self.practice = PracticeSession(self.rec)
        self.tracker = HandTracker(num_hands=2 if self.rec.needs_two_hands else 1)
        self.cap = cv2.VideoCapture(0)

        # In-app recording state
        self.rec_mode = None         # None, 'phrase_countdown', 'phrase_recording', 'static_recording'
        self.rec_label = ""
        self.rec_t0 = 0.0
        self.rec_frames = []
        self.rec_remaining = 0
        self.static_count = 0
        self.static_csv_file = None
        self.static_writer = None
        self.training_busy = False

        self.practice_active = False
        self.guide_active = False
        self.guide_entries = []
        self.guide_filtered = []
        self.guide_seq = []
        self.guide_frame_idx = 0
        self._photo = None

        self._configure_styles()
        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._update_frame()
        self._animate_guide_preview()

    def _configure_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=self.BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=self.CARD_ALT, foreground=self.FG, padding=(9, 6), font=("Segoe UI Variable Text", 9, "bold"))
        style.map("TNotebook.Tab", background=[("selected", self.ACCENT)], foreground=[("selected", self.LIGHT_FG)])
        style.configure("TProgressbar", troughcolor=self.CARD_ALT, background=self.GREEN, thickness=12)
        style.configure("Guide.Treeview", background="#FFF5F8", fieldbackground="#FFF5F8", foreground=self.FG, rowheight=24, borderwidth=0, font=("Segoe UI Variable Text", 9))
        style.configure("Guide.Treeview.Heading", background=self.CARD_ALT, foreground=self.FG, relief="flat", font=("Segoe UI Variable Text", 9, "bold"))
        style.map("Guide.Treeview", background=[("selected", self.ACCENT)], foreground=[("selected", self.LIGHT_FG)])

    def _btn(self, parent, text, cmd, bg=None, fg=None, width=None):
        btn_bg = bg or self.CARD_ALT
        btn_fg = fg or (self.LIGHT_FG if btn_bg in (self.ACCENT, self.ACCENT_DARK, self.LEFT_DARK, self.LEFT_CARD) else self.FG)
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=btn_bg,
            fg=btn_fg,
            activebackground=self.ACCENT_HOVER,
            activeforeground=self.LIGHT_FG,
            relief="flat",
            bd=0,
            padx=10,
            pady=6,
            cursor="hand2",
            font=("Segoe UI Variable Text", 9, "bold"),
            width=width,
        )

    def _build_layout(self):
        # Top Header (title centered)
        header = tk.Frame(self.root, bg=self.ACCENT, height=54)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="SignTalk", bg=self.ACCENT, fg=self.LIGHT_FG, font=("Segoe UI Variable Display", 21, "bold")).place(relx=0.5, rely=0.5, anchor="center")
        self.header_info = tk.Label(header, text="", bg=self.ACCENT, fg=self.LIGHT_FG, font=("Segoe UI Variable Text", 9, "bold"))
        self.header_info.pack(side="right", padx=16)
        self._refresh_model_summary()

        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill="both", expand=True, padx=14, pady=12)

        # Left Pane (slightly darker rose pink dashboard)
        left = tk.Frame(body, bg=self.LEFT_CARD, padx=10, pady=10)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        video_card = tk.Frame(left, bg=self.LEFT_DARK, padx=8, pady=8)
        video_card.pack(fill="both", expand=True)
        self.video_label = tk.Label(video_card, bg="#3B1626")
        self.video_label.pack(fill="both", expand=True)

        # Word suggestions bar
        sug_frame = tk.Frame(left, bg=self.LEFT_CARD)
        sug_frame.pack(fill="x", pady=(8, 4))
        tk.Label(sug_frame, text="Suggestions:", bg=self.LEFT_CARD, fg=self.LIGHT_FG, font=("Segoe UI Variable Text", 9, "bold")).pack(side="left", padx=(0, 8))
        self.suggestion_btns = []
        for i in range(3):
            b = self._btn(sug_frame, "-", lambda idx=i: self._pick_suggestion(idx), bg=self.LEFT_DARK, fg=self.LIGHT_FG)
            b.pack(side="left", padx=4)
            b.configure(state="disabled")
            self.suggestion_btns.append(b)

        # Sentence display + controls
        sent_card = tk.Frame(left, bg=self.LEFT_DARK, padx=12, pady=10)
        sent_card.pack(fill="x", pady=(4, 0))
        self.sentence_var = tk.StringVar(value="Your signed sentence appears here...")
        tk.Label(
            sent_card,
            textvariable=self.sentence_var,
            bg=self.LEFT_DARK,
            fg=self.LIGHT_FG,
            font=("Segoe UI Variable Text", 15, "bold"),
            anchor="w",
            wraplength=680,
            justify="left",
        ).pack(fill="x", pady=(0, 8))

        btn_row = tk.Frame(sent_card, bg=self.LEFT_DARK)
        btn_row.pack(fill="x")
        self._btn(btn_row, "Speak Sentence", self._speak_sentence, bg=self.ACCENT_DARK, fg=self.LIGHT_FG).pack(side="left", padx=(0, 6))
        self._btn(btn_row, "Space", self.rec.add_space).pack(side="left", padx=4)
        self._btn(btn_row, "Backspace", self.rec.backspace).pack(side="left", padx=4)
        self._btn(btn_row, "Clear", self.rec.reset_sentence).pack(side="left", padx=4)
        self._btn(btn_row, "Copy", self._copy_sentence).pack(side="left", padx=4)
        self._btn(btn_row, "Save .txt", self._save_transcript).pack(side="left", padx=4)

        # Right Pane: Notebook Tabs (widened so all 4 tab titles fit cleanly)
        right = tk.Frame(body, bg=self.BG, width=430)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)
        self.tabs.bind("<<NotebookTabChanged>>", self._on_tab_change)

        self._build_interpreter_tab()
        self._build_guide_tab()
        self._build_practice_tab()
        self._build_train_tab()

    def _build_interpreter_tab(self):
        tab = tk.Frame(self.tabs, bg=self.CARD, padx=14, pady=14)
        self.tabs.add(tab, text="Interpreter")

        tk.Label(tab, text="Recognition Mode", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9, "bold")).pack(anchor="w")
        self.mode_var = tk.StringVar(value="auto")
        mode_row = tk.Frame(tab, bg=self.CARD)
        mode_row.pack(fill="x", pady=(4, 12))
        for val, text in [("auto", "Auto (All)"), ("letters", "Letters Only"), ("words", "Words Only")]:
            tk.Radiobutton(
                mode_row, text=text, variable=self.mode_var, value=val,
                command=lambda: self.rec.set_mode(self.mode_var.get()),
                bg=self.CARD, fg=self.FG, selectcolor="#FFF5F8", activebackground=self.CARD,
                activeforeground=self.FG, font=("Segoe UI Variable Text", 9)
            ).pack(side="left", padx=(0, 8))

        tk.Label(tab, text="Voice & Speech Mode", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9, "bold")).pack(anchor="w")
        self.speak_mode_var = tk.StringVar(value="live")
        sp_row = tk.Frame(tab, bg=self.CARD)
        sp_row.pack(fill="x", pady=(4, 8))
        for val, text in [("live", "Live (Letter & Word)"), ("sentence", "Sentence Mode")]:
            tk.Radiobutton(
                sp_row, text=text, variable=self.speak_mode_var, value=val,
                command=lambda: setattr(self.rec, "speak_mode", self.speak_mode_var.get()),
                bg=self.CARD, fg=self.FG, selectcolor="#FFF5F8", activebackground=self.CARD,
                activeforeground=self.FG, font=("Segoe UI Variable Text", 9)
            ).pack(side="left", padx=(0, 10))

        lang_row = tk.Frame(tab, bg=self.CARD)
        lang_row.pack(fill="x", pady=(4, 10))
        tk.Label(lang_row, text="Language:", bg=self.CARD, fg=self.FG, font=("Segoe UI Variable Text", 9)).pack(side="left")
        self.lang_var = tk.StringVar(value="en - English")
        lang_menu = ttk.Combobox(
            lang_row, textvariable=self.lang_var, state="readonly", width=18,
            values=[f"{code} - {info[0]}" for code, info in LANGUAGES.items()]
        )
        lang_menu.pack(side="left", padx=8)
        lang_menu.bind("<<ComboboxSelected>>", self._on_lang_change)

        self.mute_var = tk.BooleanVar(value=is_muted())
        tk.Checkbutton(
            tab, text="Mute voice output", variable=self.mute_var,
            command=lambda: set_muted(self.mute_var.get()),
            bg=self.CARD, fg=self.FG, selectcolor="#FFF5F8", activebackground=self.CARD,
            activeforeground=self.FG, font=("Segoe UI Variable Text", 9)
        ).pack(anchor="w")

        self.autocorrect_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            tab, text="Auto-correct partial word on Space", variable=self.autocorrect_var,
            command=lambda: setattr(self.rec, "auto_correct", self.autocorrect_var.get()),
            bg=self.CARD, fg=self.FG, selectcolor="#FFF5F8", activebackground=self.CARD,
            activeforeground=self.FG, font=("Segoe UI Variable Text", 9)
        ).pack(anchor="w", pady=(2, 14))

        # Hold progress
        tk.Label(tab, text="Letter Hold Lock-In", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9, "bold")).pack(anchor="w")
        self.hold_bar = ttk.Progressbar(tab, maximum=100, value=0)
        self.hold_bar.pack(fill="x", pady=(4, 14))

        # Top-3 predictions
        tk.Label(tab, text="Top-3 Live Predictions", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9, "bold")).pack(anchor="w", pady=(0, 6))
        self.top3_rows = []
        for _ in range(3):
            row = tk.Frame(tab, bg=self.CARD_ALT, padx=8, pady=6)
            row.pack(fill="x", pady=3)
            lbl = tk.Label(row, text="-", bg=self.CARD_ALT, fg=self.FG, font=("Segoe UI Variable Text", 10, "bold"), width=12, anchor="w")
            lbl.pack(side="left")
            bar = ttk.Progressbar(row, maximum=100, value=0)
            bar.pack(side="left", fill="x", expand=True, padx=8)
            pct = tk.Label(row, text="0%", bg=self.CARD_ALT, fg=self.MUTED, font=("Segoe UI Variable Text", 9), width=5, anchor="e")
            pct.pack(side="right")
            self.top3_rows.append((lbl, bar, pct))

    def _build_guide_tab(self):
        tab = tk.Frame(self.tabs, bg=self.CARD, padx=12, pady=12)
        self.tabs.add(tab, text="Sign Guide")

        # Filter + Search bar
        self.guide_filter_var = tk.StringVar(value="all")
        filter_row = tk.Frame(tab, bg=self.CARD)
        filter_row.pack(fill="x", pady=(0, 6))
        self.guide_filter_btns = {}
        for val, text in [("all", "All"), ("phrase", "Phrases"), ("letter", "A-Z")]:
            rb = tk.Radiobutton(
                filter_row, text=text, variable=self.guide_filter_var, value=val,
                command=self._filter_guide_list,
                bg=self.CARD, fg=self.FG, selectcolor="#FFF5F8", activebackground=self.CARD,
                activeforeground=self.FG, font=("Segoe UI Variable Text", 9, "bold")
            )
            rb.pack(side="left", padx=(0, 8))
            self.guide_filter_btns[val] = rb

        search_row = tk.Frame(tab, bg=self.CARD)
        search_row.pack(fill="x", pady=(0, 8))
        tk.Label(search_row, text="Search:", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9)).pack(side="left")
        self.guide_search_var = tk.StringVar()
        self.guide_search_var.trace_add("write", lambda *_: self._filter_guide_list())
        tk.Entry(
            search_row, textvariable=self.guide_search_var,
            bg=self.CARD_ALT, fg=self.FG, insertbackground=self.FG, relief="flat"
        ).pack(side="left", fill="x", expand=True, padx=(8, 0), ipady=3)

        # Scrollable list of all signs and phrases
        tree_wrap = tk.Frame(tab, bg=self.CARD)
        tree_wrap.pack(fill="both", expand=True)
        self.guide_tree = ttk.Treeview(
            tree_wrap,
            columns=("sign", "kind", "guide"),
            show="headings",
            style="Guide.Treeview",
            selectmode="browse",
        )
        self.guide_tree.heading("sign", text="Sign")
        self.guide_tree.heading("kind", text="Type")
        self.guide_tree.heading("guide", text="How to Sign")
        self.guide_tree.column("sign", width=95, minwidth=80, stretch=False)
        self.guide_tree.column("kind", width=62, minwidth=55, stretch=False)
        self.guide_tree.column("guide", width=180, minwidth=120, stretch=True)

        scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.guide_tree.yview)
        self.guide_tree.configure(yscrollcommand=scroll.set)
        self.guide_tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.guide_tree.bind("<<TreeviewSelect>>", self._on_guide_select)

        # Detail & Animated Hand Preview card
        detail = tk.Frame(tab, bg=self.CARD_ALT, padx=10, pady=10)
        detail.pack(fill="x", pady=(10, 0))

        self.guide_canvas = tk.Canvas(detail, width=130, height=118, bg=self.LEFT_DARK, highlightthickness=1, highlightbackground=self.ACCENT)
        self.guide_canvas.pack(side="left", padx=(0, 10))

        info_col = tk.Frame(detail, bg=self.CARD_ALT)
        info_col.pack(side="left", fill="both", expand=True)
        self.guide_title_var = tk.StringVar(value="Select a sign")
        tk.Label(info_col, textvariable=self.guide_title_var, bg=self.CARD_ALT, fg=self.GREEN, font=("Segoe UI Variable Display", 13, "bold"), anchor="w").pack(fill="x")
        self.guide_sub_var = tk.StringVar(value="")
        tk.Label(info_col, textvariable=self.guide_sub_var, bg=self.CARD_ALT, fg=self.MUTED, font=("Segoe UI Variable Text", 8), anchor="w").pack(fill="x")
        self.guide_desc_var = tk.StringVar(value="")
        tk.Label(info_col, textvariable=self.guide_desc_var, bg=self.CARD_ALT, fg=self.FG, font=("Segoe UI Variable Text", 9), wraplength=200, justify="left", anchor="w").pack(fill="x", pady=(4, 6))
        self._btn(info_col, "Hear Sign", self._hear_selected_guide, bg=self.ACCENT).pack(anchor="w")

        self._refresh_guide_data()

    def _build_practice_tab(self):
        tab = tk.Frame(self.tabs, bg=self.CARD, padx=14, pady=14)
        self.tabs.add(tab, text="Practice Quiz")

        tk.Label(tab, text="Quiz Category", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9, "bold")).pack(anchor="w")
        self.quiz_cat = tk.StringVar(value="mixed")
        cat_row = tk.Frame(tab, bg=self.CARD)
        cat_row.pack(fill="x", pady=(4, 14))
        for val, text in [("mixed", "Mixed"), ("letters", "Letters"), ("phrases", "Phrases")]:
            tk.Radiobutton(
                cat_row, text=text, variable=self.quiz_cat, value=val,
                command=self._set_quiz_category,
                bg=self.CARD, fg=self.FG, selectcolor="#FFF5F8", activebackground=self.CARD,
                activeforeground=self.FG, font=("Segoe UI Variable Text", 9)
            ).pack(side="left", padx=(0, 10))

        prompt_box = tk.Frame(tab, bg=self.CARD_ALT, padx=14, pady=20)
        prompt_box.pack(fill="x", pady=8)
        tk.Label(prompt_box, text="Sign This:", bg=self.CARD_ALT, fg=self.MUTED, font=("Segoe UI Variable Text", 10)).pack()
        self.quiz_target_var = tk.StringVar(value=self.practice.display_target())
        tk.Label(prompt_box, textvariable=self.quiz_target_var, bg=self.CARD_ALT, fg=self.GREEN, font=("Segoe UI Variable Display", 26, "bold")).pack(pady=6)

        q_btns = tk.Frame(tab, bg=self.CARD)
        q_btns.pack(fill="x", pady=8)
        self._btn(q_btns, "Hear Target", lambda: speak(self.practice.display_target()), bg=self.ACCENT).pack(side="left", padx=(0, 6))
        self._btn(q_btns, "Skip Sign", self._skip_quiz).pack(side="left", padx=4)

        self.quiz_score_var = tk.StringVar(value="Score: 0 / 0 (0%) | Streak: 0")
        tk.Label(tab, textvariable=self.quiz_score_var, bg=self.CARD, fg=self.FG, font=("Segoe UI Variable Text", 10, "bold")).pack(anchor="w", pady=(14, 4))
        self.quiz_feedback_var = tk.StringVar(value=self.practice.feedback)
        tk.Label(tab, textvariable=self.quiz_feedback_var, bg=self.CARD, fg=self.AMBER, font=("Segoe UI Variable Text", 9), wraplength=380, justify="left").pack(anchor="w")

    def _build_train_tab(self):
        tab = tk.Frame(self.tabs, bg=self.CARD, padx=14, pady=12)
        self.tabs.add(tab, text="Add & Retrain")

        # Dynamic phrase section
        tk.Label(tab, text="1. Add Dynamic Phrase (2-sec clips)", bg=self.CARD, fg=self.FG, font=("Segoe UI Variable Text", 10, "bold")).pack(anchor="w")

        pack_row = tk.Frame(tab, bg=self.CARD)
        pack_row.pack(fill="x", pady=(6, 2))
        tk.Label(pack_row, text="Quick Pack:", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9)).pack(side="left")
        self.pack_labels = [
            "YES", "NO", "GOOD", "FINE", "WATER", "WHO",
            "WHERE", "YOU", "CALL", "COME", "LISTEN", "BYE", "NONE",
        ]
        self.pack_var = tk.StringVar(value="YES")
        pack_combo = ttk.Combobox(pack_row, textvariable=self.pack_var, state="readonly", width=16, values=self.pack_labels)
        pack_combo.pack(side="left", padx=8)
        pack_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_pack_phrase(self.pack_var.get()))
        self.pack_count_var = tk.StringVar(value="")
        tk.Label(pack_row, textvariable=self.pack_count_var, bg=self.CARD, fg=self.GREEN, font=("Segoe UI Variable Text", 9, "bold")).pack(side="left")

        self.phrase_hint_var = tk.StringVar(value="")
        tk.Label(tab, textvariable=self.phrase_hint_var, bg=self.CARD, fg=self.GREEN, font=("Segoe UI Variable Text", 8, "bold"), wraplength=380, justify="left").pack(anchor="w", pady=(0, 4))

        form = tk.Frame(tab, bg=self.CARD)
        form.pack(fill="x", pady=4)
        tk.Label(form, text="Label (e.g. WATER):", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9)).grid(row=0, column=0, sticky="w")
        self.phrase_label_entry = tk.Entry(form, bg=self.CARD_ALT, fg=self.FG, insertbackground=self.FG, relief="flat")
        self.phrase_label_entry.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=2)
        tk.Label(form, text="Display (English):", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9)).grid(row=1, column=0, sticky="w")
        self.phrase_en_entry = tk.Entry(form, bg=self.CARD_ALT, fg=self.FG, insertbackground=self.FG, relief="flat")
        self.phrase_en_entry.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=2)
        tk.Label(form, text="Hindi (optional):", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9)).grid(row=2, column=0, sticky="w")
        self.phrase_hi_entry = tk.Entry(form, bg=self.CARD_ALT, fg=self.FG, insertbackground=self.FG, relief="flat")
        self.phrase_hi_entry.grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=2)
        form.columnconfigure(1, weight=1)
        self._load_pack_phrase("YES")

        p_btns = tk.Frame(tab, bg=self.CARD)
        p_btns.pack(fill="x", pady=(4, 6))
        self._btn(p_btns, "Record 1 Clip", lambda: self._start_phrase_rec(1), bg=self.ACCENT).pack(side="left", padx=(0, 6))
        self._btn(p_btns, "Record 5 Clips", lambda: self._start_phrase_rec(5)).pack(side="left", padx=4)
        self._btn(p_btns, "Retrain Words", self._retrain_words, bg=self.ACCENT_DARK).pack(side="left", padx=4)

        # Static sign section
        tk.Frame(tab, bg=self.CARD_ALT, height=2).pack(fill="x", pady=12)
        tk.Label(tab, text="2. Add Static Sign (SPACE, DEL, 0-9)", bg=self.CARD, fg=self.FG, font=("Segoe UI Variable Text", 10, "bold")).pack(anchor="w")
        s_form = tk.Frame(tab, bg=self.CARD)
        s_form.pack(fill="x", pady=6)
        tk.Label(s_form, text="Label:", bg=self.CARD, fg=self.MUTED, font=("Segoe UI Variable Text", 9)).pack(side="left")
        self.static_label_entry = tk.Entry(s_form, bg=self.CARD_ALT, fg=self.FG, insertbackground=self.FG, relief="flat", width=16)
        self.static_label_entry.insert(0, "SPACE")
        self.static_label_entry.pack(side="left", padx=8)

        s_btns = tk.Frame(tab, bg=self.CARD)
        s_btns.pack(fill="x", pady=4)
        self.static_rec_btn = self._btn(s_btns, "Start Static Rec", self._toggle_static_rec, bg=self.ACCENT)
        self.static_rec_btn.pack(side="left", padx=(0, 6))
        self._btn(s_btns, "Retrain Letters", self._retrain_letters, bg=self.ACCENT_DARK).pack(side="left", padx=4)

        self.train_status_var = tk.StringVar(value="Ready to record new signs or retrain.")
        tk.Label(tab, textvariable=self.train_status_var, bg=self.CARD, fg=self.AMBER, font=("Segoe UI Variable Text", 9), wraplength=380, justify="left").pack(anchor="w", pady=(12, 0))

    def _refresh_model_summary(self):
        lc = len(self.rec.model.classes_) if self.rec.model is not None else 0
        wc = len([c for c in self.rec.word_model.classes_ if c != "NONE"]) if self.rec.word_model is not None else 0
        self.header_info.configure(text=f"Static classes: {lc}  |  Phrases: {wc}")

    def _on_tab_change(self, _event):
        selected = self.tabs.tab(self.tabs.select(), "text")
        self.practice_active = (selected == "Practice Quiz")
        self.guide_active = (selected == "Sign Guide")

    def _refresh_guide_data(self):
        self.guide_entries = get_guide_entries(self.rec.model, self.rec.word_model)
        phrases_n = sum(1 for e in self.guide_entries if e["kind"] == "phrase")
        letters_n = sum(1 for e in self.guide_entries if e["kind"] == "letter")
        self.guide_filter_btns["all"].configure(text=f"All ({len(self.guide_entries)})")
        self.guide_filter_btns["phrase"].configure(text=f"Phrases ({phrases_n})")
        self.guide_filter_btns["letter"].configure(text=f"A-Z ({letters_n})")
        self._filter_guide_list()

    def _filter_guide_list(self):
        flt = self.guide_filter_var.get()
        q = self.guide_search_var.get().strip().lower()
        self.guide_filtered = [
            e for e in self.guide_entries
            if (flt == "all" or e["kind"] == flt)
            and (not q or q in e["display"].lower() or q in e["key"].lower() or q in e["guide"].lower())
        ]
        self.guide_tree.delete(*self.guide_tree.get_children())
        for idx, entry in enumerate(self.guide_filtered):
            kind_label = "Phrase" if entry["kind"] == "phrase" else "Static"
            self.guide_tree.insert("", "end", iid=str(idx), values=(entry["display"], kind_label, entry["guide"]))
        if self.guide_filtered:
            self.guide_tree.selection_set("0")
            self._show_guide_entry(self.guide_filtered[0])
        else:
            self.guide_seq = []
            self.guide_canvas.delete("all")
            self.guide_title_var.set("No matching signs")
            self.guide_sub_var.set("")
            self.guide_desc_var.set("Try another search term or filter.")

    def _on_guide_select(self, _event):
        sel = self.guide_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.guide_filtered):
            self._show_guide_entry(self.guide_filtered[idx])

    def _show_guide_entry(self, entry):
        self.guide_title_var.set(entry["display"])
        if entry["kind"] == "phrase":
            sub = f"Phrase ({entry['clips']} clips)"
            if entry["hi"]:
                sub += f"  |  {entry['hi']}"
        else:
            sub = "Static Sign (hold 1s)"
        self.guide_sub_var.set(sub)
        self.guide_desc_var.set(entry["guide"])
        self.guide_seq = load_sample_sequence(entry["kind"], entry["key"])
        self.guide_frame_idx = 0
        self._draw_guide_pose()

    def _draw_guide_pose(self):
        self.guide_canvas.delete("all")
        if not self.guide_seq:
            self.guide_canvas.create_text(65, 59, text="No preview", fill=self.MUTED, font=("Segoe UI Variable Text", 9))
            return
        pts = self.guide_seq[self.guide_frame_idx % len(self.guide_seq)]
        # Normalize bounding box cleanly into 130x118 canvas
        xs, ys = pts[:, 0], pts[:, 1]
        min_x, max_x = float(xs.min()), float(xs.max())
        min_y, max_y = float(ys.min()), float(ys.max())
        span = max(max_x - min_x, max_y - min_y, 0.4)
        scale = 84.0 / span
        cx = 65.0 - ((min_x + max_x) / 2.0) * scale
        cy = 59.0 - ((min_y + max_y) / 2.0) * scale
        coords = [(cx + float(x) * scale, cy + float(y) * scale) for x, y in zip(xs, ys)]

        for a, b in HAND_CONNECTIONS:
            self.guide_canvas.create_line(coords[a][0], coords[a][1], coords[b][0], coords[b][1], fill="#FDE8EF", width=2)
        for i, (px, py) in enumerate(coords):
            r = 3 if i in (0, 4, 8, 12, 16, 20) else 2
            color = "#FFFFFF" if i in (4, 8, 12, 16, 20) else ("#FCE0EA" if i == 0 else "#F472B6")
            self.guide_canvas.create_oval(px - r, py - r, px + r, py + r, fill=color, outline="")

    def _animate_guide_preview(self):
        if self.guide_active and len(self.guide_seq) > 1:
            self.guide_frame_idx = (self.guide_frame_idx + 1) % len(self.guide_seq)
            self._draw_guide_pose()
        self.root.after(70, self._animate_guide_preview)

    def _hear_selected_guide(self):
        text = self.guide_title_var.get()
        if text and text not in ("Select a sign", "No matching signs"):
            speak(text)

    def _on_lang_change(self, _event):
        code = self.lang_var.get().split(" - ")[0]
        set_language(code)

    def _speak_sentence(self):
        if not self.rec.speak_full_sentence():
            messagebox.showinfo(APP_NAME, "Sign a few letters or words first!")

    def _copy_sentence(self):
        text = self.rec.sentence.strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)

    def _save_transcript(self):
        text = self.rec.sentence.strip()
        if not text:
            messagebox.showinfo(APP_NAME, "Nothing to save yet.")
            return
        default_name = f"signtalk_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile=default_name, filetypes=[("Text files", "*.txt")])
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text + "\n")

    def _pick_suggestion(self, idx):
        text = self.suggestion_btns[idx].cget("text")
        if text and text != "-":
            self.rec.apply_word_suggestion(text)

    def _set_quiz_category(self):
        self.practice.category = self.quiz_cat.get()
        self.practice.next_prompt(skip=False)
        self._refresh_quiz_ui()

    def _skip_quiz(self):
        self.practice.next_prompt(skip=True)
        self._refresh_quiz_ui()

    def _refresh_quiz_ui(self):
        self.quiz_target_var.set(self.practice.display_target())
        self.quiz_score_var.set(
            f"Score: {self.practice.correct} / {self.practice.attempts} "
            f"({self.practice.accuracy():.0f}%) | Streak: {self.practice.streak}"
        )
        self.quiz_feedback_var.set(self.practice.feedback)

    def _load_pack_phrase(self, label):
        meta = load_phrase_metadata().get(label, {})
        self.phrase_label_entry.delete(0, tk.END)
        self.phrase_label_entry.insert(0, label)
        self.phrase_en_entry.delete(0, tk.END)
        self.phrase_en_entry.insert(0, meta.get("en", label))
        self.phrase_hi_entry.delete(0, tk.END)
        self.phrase_hi_entry.insert(0, meta.get("hi", ""))
        folder = os.path.join("data", "words", label)
        count = len(os.listdir(folder)) if os.path.isdir(folder) else 0
        self.pack_count_var.set(f"{count}/30 clips")
        hint = meta.get("hint", "Hold letters, rest, or wave casually" if label == "NONE" else "")
        self.phrase_hint_var.set(f"How to sign: {hint}" if hint else "")

    def _start_phrase_rec(self, count):
        if self.rec_mode is not None or self.training_busy:
            return
        label = "".join(ch for ch in self.phrase_label_entry.get().strip().upper() if ch.isalnum() or ch == "_")
        if not label:
            messagebox.showwarning(APP_NAME, "Enter a phrase label first (e.g. WATER or NONE).")
            return
        en_text = self.phrase_en_entry.get().strip() or label
        hi_text = self.phrase_hi_entry.get().strip()
        if label != "NONE":
            save_phrase_metadata(label, en_text=en_text, hi_text=hi_text or None)
        self.rec_label = label
        self.rec_remaining = count
        self.rec_mode = "phrase_countdown"
        self.rec_t0 = time.time()
        self.train_status_var.set(f"Get ready to sign {label} ({count} clip(s))...")

    def _toggle_static_rec(self):
        if self.training_busy:
            return
        if self.rec_mode == "static_recording":
            self._stop_static_rec()
            return
        if self.rec_mode is not None:
            return
        label = self.static_label_entry.get().strip().upper()
        if not label:
            messagebox.showwarning(APP_NAME, "Enter a static sign label (e.g. SPACE, DEL, 5).")
            return
        csv_path = "data/dataset.csv"
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        new_file = not os.path.exists(csv_path)
        self.static_csv_file = open(csv_path, "a", newline="")
        self.static_writer = csv.writer(self.static_csv_file)
        if new_file:
            feat_dim = 126 if self.rec.static_two_hands else 63
            self.static_writer.writerow(["label"] + [f"f{i}" for i in range(feat_dim)])
        self.rec_label = label
        self.static_count = 0
        self.rec_mode = "static_recording"
        self.static_rec_btn.configure(text="Stop Static Rec", bg="#B91C1C")
        self.train_status_var.set(f"Recording static samples for {label}...")

    def _stop_static_rec(self):
        if self.static_csv_file:
            self.static_csv_file.close()
            self.static_csv_file = None
            self.static_writer = None
        self.rec_mode = None
        self.static_rec_btn.configure(text="Start Static Rec", bg=self.ACCENT)
        self.train_status_var.set(f"Saved {self.static_count} static samples for {self.rec_label}. Click 'Retrain Letters'.")

    def _retrain_words(self):
        if self.training_busy or self.rec_mode is not None:
            return
        self.training_busy = True
        self.train_status_var.set("Training words model with augmentation...")

        def worker():
            try:
                summary = train_words_model(verbose=False)
                self.root.after(0, lambda: self._on_train_done(f"Words model updated! Test accuracy: {summary['accuracy']:.1f}% ({len(summary['classes'])} classes)"))
            except Exception as exc:
                self.root.after(0, lambda: self._on_train_done(f"Word training failed: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _retrain_letters(self):
        if self.training_busy or self.rec_mode is not None:
            return
        self.training_busy = True
        self.train_status_var.set("Training static letters model...")

        def worker():
            try:
                summary = train_letters_model(verbose=False)
                self.root.after(0, lambda: self._on_train_done(f"Letters model updated! Test accuracy: {summary['accuracy']:.1f}% ({len(summary['classes'])} classes)"))
            except Exception as exc:
                self.root.after(0, lambda: self._on_train_done(f"Letter training failed: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_train_done(self, message):
        self.training_busy = False
        self.rec.reload_models()
        self._refresh_model_summary()
        self._refresh_guide_data()
        self.practice.next_prompt(skip=False)
        self._refresh_quiz_ui()
        self.train_status_var.set(message)

    def _handle_in_app_recording(self, hands, now):
        if self.rec_mode == "phrase_countdown":
            left = COUNTDOWN - (now - self.rec_t0)
            status = f"Recording {self.rec_label}: get ready {math.ceil(max(left, 0))}"
            if left <= 0:
                self.rec_mode = "phrase_recording"
                self.rec_t0 = now
                self.rec_frames = []
            return status

        if self.rec_mode == "phrase_recording":
            if hands:
                feat = two_hand_frame_features(hands) if self.rec.words_two_hands else frame_features(hands[0])
            else:
                feat = None
            self.rec_frames.append(feat)
            status = f"GO! Sign {self.rec_label} ({CLIP_SECONDS - (now - self.rec_t0):.1f}s)"
            if now - self.rec_t0 >= CLIP_SECONDS:
                seq = clip_to_sequence(self.rec_frames)
                folder = os.path.join("data", "words", self.rec_label)
                if seq is None:
                    self.train_status_var.set(f"{self.rec_label}: hand not seen enough, retrying...")
                else:
                    os.makedirs(folder, exist_ok=True)
                    np.save(os.path.join(folder, f"{int(now * 1000)}.npy"), seq)
                    total = len(os.listdir(folder))
                    self.rec_remaining -= 1
                    if self.rec_label == self.pack_var.get():
                        self.pack_count_var.set(f"{total}/30 clips")
                    self.train_status_var.set(f"Saved clip for {self.rec_label} (total: {total}). Remaining: {self.rec_remaining}")
                if self.rec_remaining > 0:
                    self.rec_mode = "phrase_countdown"
                    self.rec_t0 = now
                else:
                    self.rec_mode = None
            return status

        if self.rec_mode == "static_recording":
            if hands and self.static_writer is not None:
                feats = extract_two_hand_features(hands) if self.rec.static_two_hands else extract_features(hands[0])
                self.static_writer.writerow([self.rec_label] + list(feats))
                self.static_count += 1
            return f"Recording static {self.rec_label}: {self.static_count} samples"

        return None

    def _update_frame(self):
        ok, frame = self.cap.read()
        if ok:
            frame = cv2.flip(frame, 1)
            hands = self.tracker.find_all(frame)
            if hands:
                draw_hands(frame, hands)

            now = time.time()
            rec_status = self._handle_in_app_recording(hands, now)
            if rec_status is not None:
                overlay_frame = render_ui(frame, rec_status, "", 0.0, show_chrome=False)
            else:
                res = self.rec.process(hands, now=now)
                overlay_frame = render_ui(frame, res["status"], res["sentence"], res["hold_progress"], show_chrome=False)

                self.sentence_var.set(res["sentence"] or "Your signed sentence appears here...")
                self.hold_bar["value"] = int(res["hold_progress"] * 100)

                for i, btn in enumerate(self.suggestion_btns):
                    if i < len(res["suggestions"]):
                        btn.configure(text=res["suggestions"][i], state="normal")
                    else:
                        btn.configure(text="-", state="disabled")

                for i, (lbl, bar, pct) in enumerate(self.top3_rows):
                    if i < len(res["top3"]):
                        name, p = res["top3"][i]
                        lbl.configure(text=name)
                        bar["value"] = int(p * 100)
                        pct.configure(text=f"{p:.0%}")
                    else:
                        lbl.configure(text="-")
                        bar["value"] = 0
                        pct.configure(text="0%")

                if self.practice_active and self.practice.check(res):
                    self._refresh_quiz_ui()

            rgb = cv2.cvtColor(overlay_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            # Fit cleanly to display area
            w = max(480, self.video_label.winfo_width())
            h = max(360, self.video_label.winfo_height())
            img.thumbnail((w, h), Image.Resampling.BILINEAR)
            self._photo = ImageTk.PhotoImage(img)
            self.video_label.configure(image=self._photo)

        self.root.after(15, self._update_frame)

    def on_close(self):
        if self.rec_mode == "static_recording":
            self._stop_static_rec()
        if self.cap is not None:
            self.cap.release()
        self.tracker.close()
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignTalk Real-Time Sign Language Interpreter")
    parser.add_argument("--overlay", action="store_true", help="Run lightweight OpenCV window instead of dashboard GUI.")
    args = parser.parse_args()
    if args.overlay:
        run_opencv_overlay()
    else:
        root = tk.Tk()
        SignTalkGUI(root)
        root.mainloop()
