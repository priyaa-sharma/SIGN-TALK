## SignTalk: Sign Language Interpreter using Machine Learning

SignTalk turns hand signs into text and spoken words in real time using a standard webcam. It recognises static signs (A–Z) movement-based phrases, and speaks output in multiple languages using neural TTS.

## Features

- **Alphabet, Numbers & Control Signs**: Static hand shapes with a visual 1-second hold progress bar and Top-3 confidence display.
- **Movement-Based Phrases**: Recognises dynamic 2-second word clips (`HELLO`, `THANKYOU`, `SORRY`, `PLEASE`, `ILOVEYOU`, and many more plus any custom phrases you add in `data/words/`).
- **Interactive Dashboard (`app.py`)**:
  - Mode switcher: **Auto (All)**, **Letters Only**, **Words Only**
  - **Sentence Mode & Autocorrect**: Word suggestions bar + optional auto-correct on `SPACE` + **Speak Sentence**, **Copy**, and **Save Transcript (`.txt`)**
  - **Sign Guide Tab**: Searchable list of all active `A–Z` letters and trained phrases with step-by-step signing instructions and animated hand-skeleton previews
  - **Practice Quiz Mode**: Prompts random letters or phrases and tracks accuracy and streak
  - **In-App Sign Recorder & Retrainer**: Record new 2-second phrase clips or static signs and retrain models without leaving the app
- **Multilingual AI Voice**: Neural TTS via `edge-tts` supporting English, Hindi, Spanish, and French (with phrase translations in `data/phrases.json` and offline `pyttsx3` fallback).
- **Training Augmentation & Model Benchmarking**: `train_words.py` applies speed-warping and landmark noise augmentation on the training split; `benchmark.py` compares Random Forest, Extra Trees, SVM, MLP, and KNN and saves `benchmark_results.png`.
- **Optional Two-Hand Mode**: `--two-hands` support in `collect_data.py` and `record_words.py`.

## DEMO
<img width="899" height="494" alt="Screenshot 2026-11-28 023231" src="https://github.com/user-attachments/assets/732898e8-cbbe-4611-86ea-4917a830ada1" />
<img width="914" height="484" alt="Screenshot 2026-11-28 023146" src="https://github.com/user-attachments/assets/f7011c9f-0ad4-4499-9949-f6f05eaa9b5f" />
<img width="902" height="484" alt="Screenshot 2026-11-28 023130" src="https://github.com/user-attachments/assets/bc5d7c55-7165-4ba4-ac0e-72ba53527cc0" />
<img width="917" height="503" alt="Screenshot 2026-11-28 023046" src="https://github.com/user-attachments/assets/9c1c07b0-e75d-45b5-b6db-5e819fdd9c1c" />
<img width="346" height="446" alt="image" src="https://github.com/user-attachments/assets/f0ceeeeb-7bc5-44b5-a68a-08f0294ced92" />
<img width="344" height="401" alt="image" src="https://github.com/user-attachments/assets/ce0e2950-c765-4812-8669-d421a5a241da" />

<img width="335" height="416" alt="image" src="https://github.com/user-attachments/assets/f4860676-f765-468f-ad4a-9308118f6abf" />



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
