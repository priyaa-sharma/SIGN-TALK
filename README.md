## SignTalk: Sign Language Interpreter using Machine Learning

SignTalk turns hand signs into text and spoken words in real time using a standard webcam. It recognises static signs (A–Z, optional 0–9, `SPACE`, `DEL`, `CLEAR`, `SPEAK`), movement-based phrases, and speaks output in multiple languages using neural TTS.

## Features

- **Alphabet, Numbers & Control Signs**: Static hand shapes (A–Z, plus optional `0–9`, `SPACE`, `DEL`, `CLEAR`, `SPEAK`) with a visual 1-second hold progress bar and Top-3 confidence display.
- **Movement-Based Phrases**: Recognises dynamic 2-second word clips (`HELLO`, `THANKYOU`, `SORRY`, `PLEASE`, `ILOVEYOU`, plus any custom phrases you add in `data/words/`).
- **Interactive Dashboard (`app.py`)**:
  - Mode switcher: **Auto (All)**, **Letters Only**, **Words Only**
  - **Sentence Mode & Autocorrect**: Word suggestions bar + optional auto-correct on `SPACE` + **Speak Sentence**, **Copy**, and **Save Transcript (`.txt`)**
  - **Sign Guide Tab**: Searchable list of all active `A–Z` letters and trained phrases with step-by-step signing instructions and animated hand-skeleton previews
  - **Practice Quiz Mode**: Prompts random letters or phrases and tracks accuracy and streak
  - **In-App Sign Recorder & Retrainer**: Record new 2-second phrase clips or static signs and retrain models without leaving the app
- **Multilingual AI Voice**: Neural TTS via `edge-tts` supporting English, Hindi, Spanish, and French (with phrase translations in `data/phrases.json` and offline `pyttsx3` fallback).
- **Training Augmentation & Model Benchmarking**: `train_words.py` applies speed-warping and landmark noise augmentation on the training split; `benchmark.py` compares Random Forest, Extra Trees, SVM, MLP, and KNN and saves `benchmark_results.png`.
- **Optional Two-Hand Mode**: `--two-hands` support in `collect_data.py` and `record_words.py`.

## Setup

Requires Python 3.10+ and a webcam on Windows.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Run the Interpreter Dashboard

```bash
python app.py
```

For the lightweight OpenCV window mode (shortcuts: `C` clear, `S` speak sentence, `M` switch mode, `L` cycle language, `Backspace` delete, `Q` quit):

```bash
python app.py --overlay
```

### 2. Record & Train Static Signs (`A–Z`, `0–9`, `SPACE`, `DEL`)

```bash
python collect_data.py --preset letters
python collect_data.py --preset controls
python collect_data.py --preset numbers
python train.py
```

### 3. Record & Train Dynamic Phrases

```bash
python record_words.py --preset common
python record_words.py --labels NONE
python train_words.py
```

Add `--two-hands` to `collect_data.py` and `record_words.py` when building a two-handed dataset.

### 4. Benchmark Classifiers

```bash
python benchmark.py
```

## Tech Stack

Python, MediaPipe, OpenCV, scikit-learn, Pillow, Tkinter, edge-tts, pyttsx3, matplotlib, tabulate
