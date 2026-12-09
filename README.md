# SignScribe

**Real-Time Indian Sign Language (ISL) to English Text Generator — Built for Standard CPU Laptops**

SignScribe captures live webcam video, extracts 3D hand skeleton landmarks with MediaPipe Hands, evaluates temporal sequences with a lightweight 2-layer Bidirectional LSTM classifier (`682,589` parameters), resolves visually confusable signs using chirality-invariant geometric rules, and deterministically assembles fingerspelled letters, digits, and whole-word ISL signs into readable English text in real time—with zero GPU required.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [System Architecture & Pipeline](#system-architecture--pipeline)
- [Supported Vocabulary (97 Classes)](#supported-vocabulary-97-classes)
- [Prerequisites & Installation](#prerequisites--installation)
- [Verifying Your Setup (Preflight Checks)](#verifying-your-setup-preflight-checks)
- [Running the Application](#running-the-application)
  - [Option A: Native OpenCV Desktop Runner (Fastest)](#option-a-native-opencv-desktop-runner-fastest)
  - [Option B: Streamlit Web Dashboard](#option-b-streamlit-web-dashboard)
  - [Option C: Hand Tracker & Latency Diagnostic](#option-c-hand-tracker--latency-diagnostic)
- [ISL Signing Guide & Disambiguation Rules](#isl-signing-guide--disambiguation-rules)
- [Dataset Preparation & Training Pipeline](#dataset-preparation--training-pipeline)
  - [1. Convert Kaggle ISL Word Videos](#1-convert-kaggle-isl-word-videos)
  - [2. Convert Kaggle ISL Alphabet Landmarks CSV](#2-convert-kaggle-isl-alphabet-landmarks-csv)
  - [3. Record Custom Gestures via Webcam](#3-record-custom-gestures-via-webcam)
  - [4. Train the BiLSTM Classifier Locally (CPU)](#4-train-the-bilstm-classifier-locally-cpu)
  - [5. Optional Google Colab GPU Training](#5-optional-google-colab-gpu-training)
- [Model Specs & Performance](#model-specs--performance)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Key Capabilities

- **CPU-First Real-Time Performance**: Runs smoothly on standard laptops using PyTorch CPU (`torch==2.4.1+cpu`), MediaPipe (`0.10.18`), and a compact `2.61 MB` checkpoint (`models/classifier.pt`), with warmed CPU classifier inference around `~12–14 ms` per window.
- **Anti-Flicker Hand Tracking (`src/capture/hand_tracker.py`)**:
  - Uses MediaPipe Hands (`model_complexity=1`, `detection_confidence=0.6`, `tracking_confidence=0.55`) on horizontally mirrored frames.
  - Performs wrist/palm **spatial deduplication** (`iou_thresh=0.08`) to eliminate duplicate detections on a single hand.
  - Enforces **spatial continuity slot locking** (`distance < 0.22`) and strictly zeroes unused hand slots to eliminate phantom ghost hands.
  - Enables short **occlusion persistence** (`max_persistence_frames=2`) exclusively after 3+ confirmed two-handed frames.
- **Hand-Gated Temporal Buffering (`src/buffering/sliding_window.py`)**:
  - Buffers `30` frames (`1.2 s` at `25 FPS`) of `126`-dimensional hand vectors with `50%` overlap (`15` frames).
  - Enforces an active-frame ratio threshold (`min_active_ratio=0.6`) and resets cleanly after `6` consecutive idle frames (`max_idle_frames=6`) to avoid blending consecutive gestures.
- **Chirality-Invariant Dual-Mode Inference (`src/classifier/inference.py`)**:
  - Evaluates **two-hand signs** across 4 orientation/mirror hypotheses (canonical vs. slot-swapped, normal vs. mirrored) using group orientation arbitration (`ABEPQSTXZ` vs. `DFGHJKRWY`).
  - Evaluates **one-hand signs** across 6 batched hypotheses (left/right slot placement, horizontal mirroring, and `0.0` vs. `-1.0` padding) while masking out strictly two-hand letters.
- **Fingerspelling Mode (Logit Masking)**:
  - Masks logits of all `61` whole-word classes to `-inf` when fingerspelling mode (`alphanumeric_only=True`) is enabled, preventing random word hallucinations while spelling letters and digits.
- **Physical & Geometric Disambiguation**:
  - Resolves visually close pairs (`F` vs `X`, `E` vs `K`, `J` vs `Q`, `D` vs `X`, `M` vs `N`, `L` vs `1`, `C` vs `0`, `I` vs `1`, `U` vs `2`/`4`, `V` vs `2`, `W` vs `6`, and digits `0–9`) using normalized landmark Euclidean distances and extended finger geometry.
- **Deterministic Text Assembly (`src/text_generator/generator.py`)**:
  - Joins consecutive alphanumeric tokens (`A–Z`, `0–9`) into words, flushes spelled words when whole-word ISL tokens or spaces arrive, formats readable phrases via `WORD_DISPLAY_MAP`, handles sentence capitalization, and supports interactive `Space`, `Backspace`, and `Reset` controls without LLM overhead.
- **Two User Interfaces**:
  - **Native OpenCV Desktop App (`run_live.py`)**: Minimal-latency `800×600` live HUD window.
  - **Streamlit Web Dashboard (`src/demo/app.py`)**: Browser UI with live controls, token badges, sensitivity sliders, and an in-place JPEG streaming loop with stale-state CSS suppression to prevent UI flickering.

---

## System Architecture & Pipeline

```text
Webcam (BGR, Horizontally Mirrored)
   │
   ▼
HandTracker (src/capture/hand_tracker.py)
   ├─ MediaPipe Hands (model_complexity=1, max_num_hands=2)
   ├─ Spatial deduplication (removes duplicate boxes on 1 hand)
   ├─ Slot continuity tracking + strict zero-padding (no ghost hands)
   ├─ 2-frame occlusion persistence (confirmed 2-hand gestures only)
   └─ Output: (126,) float32 vector [Hand0: 21×3, Hand1: 21×3]
   │
   ▼
SlidingWindowBuffer (src/buffering/sliding_window.py)
   ├─ Resets buffer after 6 consecutive frames without hands
   ├─ Accumulates 30 frames (1.2 s @ 25 FPS) with 15-frame (50%) overlap
   └─ Emits window (30, 126) when >= 60% frames contain active hands
   │
   ▼
GesturePredictor (src/classifier/inference.py) + GestureClassifier (src/classifier/model.py)
   ├─ Presence gate: requires >= 12 active frames (otherwise returns IDLE)
   ├─ LayerNorm(126) → 2-Layer BiLSTM (hidden=128 → 256) → Dropout(0.3) → Linear(256, 97)
   ├─ Optional logit mask: blocks 61 word classes in Letters & Numbers mode
   ├─ Multi-hypothesis batch evaluation (4 hyps for 2-hand / 6 hyps for 1-hand)
   └─ Geometric disambiguation rules + chirality-invariant digit metrics
   │
   ▼
Stability & Debounce Filter (run_live.py / src/demo/app.py)
   ├─ Requires confidence >= conf_threshold (default 0.60)
   ├─ Requires `stability_frames` consecutive matching predictions (default 2)
   └─ Debounces identical held signs until hand lowers (IDLE) or sign changes
   │
   ▼
SignTextGenerator (src/text_generator/generator.py)
   ├─ Concatenates A–Z / 0–9 into words
   ├─ Maps whole-word ISL tokens (e.g., GOOD_MORNING → "Good morning")
   └─ Applies sentence capitalization & punctuation spacing
```

---

## Supported Vocabulary (97 Classes)

Defined in [`VOCAB`](src/config.py) (`ALPHABETS + DIGITS + ISL_WORDS` = `26 + 10 + 61 = 97` classes):

| Category | Count | Signs |
| --- | :---: | --- |
| **Two-Hand Alphabets (ISL Standard)** | 20 | `A`, `B`, `D`, `E`, `F`, `G`, `H`, `J`, `K`, `M`, `N`, `P`, `Q`, `R`, `S`, `T`, `W`, `X`, `Y`, `Z` |
| **One-Hand Alphabets** | 6 | `C`, `I`, `L`, `O`, `U`, `V` *(plus single-hand support for `W`; two-hand ISL support for `I`, `U`)* |
| **Digits (One-Handed)** | 10 | `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9` |
| **Animals** | 10 | `BEAR`, `CROCODILE`, `DEER`, `ELEPHANT`, `GIRAFFE`, `LION`, `MONKEY`, `PEACOCK`, `PIGEON`, `SPARROW` |
| **Vegetables & Food** | 9 | `BRINJAL`, `CABBAGE`, `CARROT`, `CAULIFLOWER`, `CHILLI`, `CUCUMBER`, `LEMON`, `ONION`, `RADISH` |
| **Actions & Verbs** | 10 | `BREAK`, `CLEAN`, `CLOSE`, `COME`, `COOK`, `CRY`, `DRINK`, `GIVE`, `HUG`, `JUMP` |
| **Greetings & Phrases** | 4 | `HELLO`, `GOOD_MORNING`, `GOOD_AFTERNOON`, `THANK_YOU` |
| **People & Relations** | 4 | `MAN`, `UNCLE`, `WIFE`, `WRITER` |
| **Things & Objects** | 6 | `BUDGET`, `KEY`, `KNIFE`, `TEA`, `UMBRELLA`, `VEGETABLES` |
| **Places & Proper Nouns** | 2 | `KARNATAKA`, `TEMPLE` |
| **Adjectives & States** | 6 | `BUSY`, `FEDUP`, `FEVER`, `INJURY`, `STILL`, `WRONG` |
| **Other & Multi-Word / Misc** | 10 | `EXAM`, `INTERVIEW`, `MAYBE`, `MATHS`, `POUR`, `SWITCH`, `TIGER`, `TURTLE`, `VOLCANO`, `WHAT_IS_YOUR_NAME` |

---

## Prerequisites & Installation

- **Operating System**: Windows, macOS, or Linux (CPU-only; no CUDA GPU needed)
- **Python**: Python `3.10`–`3.12` (verified on Python `3.12`)
- **Hardware**: Standard laptop/USB webcam

### Exact Installation Steps

1. **Clone the repository and enter the project directory**:
   ```bash
   git clone https://github.com/Prastab-Kumar-Biswas/SignScribe.git
   cd SignScribe
   ```

2. **Create and activate a virtual environment**:
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows (Command Prompt)**:
     ```cmd
     python -m venv venv
     venv\Scripts\activate.bat
     ```
   - **macOS / Linux**:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install CPU PyTorch first, then project dependencies**:
   > **Important:** `requirements.txt` pins `torch==2.4.1+cpu`. Install it from PyTorch's CPU wheel index **before** running `pip install -r requirements.txt` so `pip` satisfies the local `+cpu` tag cleanly.
   ```bash
   pip install torch==2.4.1+cpu --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

**Pinned Dependencies (`requirements.txt`)**:
- `torch==2.4.1+cpu`
- `numpy==1.26.4`
- `scipy==1.14.1`
- `opencv-python==4.10.0.84`
- `mediapipe==0.10.18`
- `scikit-learn==1.5.2`
- `streamlit==1.39.0`
- `tqdm==4.66.5`
- `pandas==2.2.3`

> **Note:** Pre-trained model weights (`models/classifier.pt`, 97 classes, `2.61 MB`) are already included in the repository so you can run the live application immediately after installing dependencies.

---

## Verifying Your Setup (Preflight Checks)

Run the built-in read-only readiness check before launching a demo or training run:

```bash
python -m src.preflight
```

Or fail with exit code `1` if any data or checkpoint blockers exist:

```bash
python -m src.preflight --strict
```

What `src.preflight` verifies:
1. All `97` labels in `VOCAB` are unique.
2. Any `.npy` files present in `data/raw/<LABEL>/` have shape `(30, 126)` and belong to configured vocabulary classes.
3. `models/classifier.pt` exists, loads cleanly, matches its `label_names` count (`97`), and contains only valid configured classes.

> **Fresh Clone vs. Training Mode:** Because `data/raw/` is excluded from Git (`.gitignore`), running `python -m src.preflight` on a fresh clone will report missing `.npy` training samples—this does **not** stop the live webcam apps from running with the bundled `models/classifier.pt`. Use `--strict` once `data/raw/` is populated and you are preparing to train locally. *(Note: when `data/raw/` contains tens of thousands of `.npy` files, scanning and validating every file shape can take ~1–2 minutes.)*

You can also verify the model forward pass alone without loading weights or webcam:
```bash
python -m src.classifier.model
```

---

## Running the Application

SignScribe provides two live applications and a tracker diagnostic tool. Both live applications share identical classifier weights, geometric rules, and text assembly behavior.

### Option A: Native OpenCV Desktop Runner (Fastest)

Runs directly via OpenCV (`800×600` mirrored window) with minimal UI overhead:

```bash
python run_live.py
```

- **Default Settings**: `confidence_threshold = 0.60`, `stability_threshold = 2`, starts in `Chars Only` (`alphanumeric_only=True`).
- **On-Screen HUD**: Displays live FPS, active hand count (`0`, `1`, or `2`), predicted sign + confidence + `[1-Hand]`/`[2-Hand]` tag, current recognition mode, and the live generated English sentence.
- **Keyboard Controls** *(focus the OpenCV window before pressing keys)*:
  | Key | Action |
  | :---: | --- |
  | `m` | Toggle Recognition Mode (`Chars Only` vs. `All 97 Signs`) |
  | `Space` | Finalize current fingerspelled word and insert a space |
  | `Backspace` | Delete the last fingerspelled character or committed word |
  | `c` | Clear all generated text and reset token history |
  | `q` | Quit and print final generated text to the terminal |

### Option B: Streamlit Web Dashboard

Runs an interactive local browser dashboard (`http://localhost:8501`):

```bash
streamlit run src/demo/app.py
```

1. In the left **Sidebar**, choose your **Recognition Mode**:
   - **Letters & Numbers (Fingerspelling)** *(default)* — masks out the 61 word classes to avoid false word triggers while spelling.
   - **All 97 Signs (Letters, Numbers & Words)** — enables full alphabet, digit, and ISL word recognition.
2. Adjust sliders if needed:
   - **Confidence Threshold** (`0.30` – `0.95`, default `0.60`)
   - **Stability (Consecutive Frames)** (`1` – `6`, default `2`)
   - **Webcam Index** (`0` – `4`, default `0` for built-in webcam)
3. Click **`▶️ Start Camera`** to start live `640×480` mirrored streaming.
4. Use **`␣ Add Space`**, **`⌫ Backspace`**, **`📋 Copy Text`**, **`🔄 Reset Text`**, or **`⏹️ Stop Camera`** directly from the dashboard.
5. Expand **📖 ISL Vocabulary Guide** in the sidebar to inspect supported signs and disambiguation tips inside the app.

> **UI Streaming Architecture:** `src/demo/app.py` streams JPEG frames in-place via `video_placeholder.image(..., output_format="JPEG")`, dynamically inspects `st.image` kwargs (`use_column_width` vs. `use_container_width`) for cross-version Streamlit compatibility (`1.39.0`+), and suppresses Streamlit stale-element opacity transitions to keep both the webpage and camera feed flicker-free.

### Option C: Hand Tracker & Latency Diagnostic

Benchmark webcam capture + MediaPipe landmark extraction latency against the `22 ms` budget (prints mean, median, 95th percentile, max, and in-budget frame count):

```bash
python -m src.capture.hand_tracker
```
Press `q` in the preview window to view the latency summary and exit.

---

## ISL Signing Guide & Disambiguation Rules

In Indian Sign Language (ISL), **20 letters use two hands** (`A, B, D, E, F, G, H, J, K, M, N, P, Q, R, S, T, W, X, Y, Z`) and **6 letters use one hand** (`C, I, L, O, U, V`), alongside single-handed digits (`0–9`). Keep your hands centered in the camera frame with clear lighting and hold each gesture briefly (~`0.5–1.5 s`). Between repeated identical letters (e.g., `"LL"` in `"HELLO"`), briefly lower your hands or pause out of frame so the debouncer resets on `IDLE`.

### Confusable Signs & Exact Geometric Rules (`src/classifier/inference.py`)

#### Two-Hand Disambiguation
- **`F` vs. `X`**:
  - **`F`**: Extend and cross **2 fingers** (index + middle) per hand.
  - **`X`**: Extend and cross **1 finger** (index only) on each hand.
- **`E` vs. `K`**:
  - **`E`**: Hold both hands horizontally level (`|wrist_dy| <= 0.25`).
  - **`K`**: Hold the reaching hand **high above** the base hand (`|wrist_dy| >= 0.35`).
- **`J` vs. `Q` (and `P/W/G/X`)**:
  - **`J`**: Hold the base open palm lower down and draw from higher above (`|wrist_dy| >= 0.28`).
  - **`Q`**: Hook index onto thumb at roughly the **same horizontal level** (`|wrist_dy| <= 0.22`).
- **`D` vs. `X`**:
  - **`D`**: One hand forms an upright stem (`|wrist_dy| >= 0.14`).
  - **`X`**: Index fingers cross at the same level (`|wrist_dy| <= 0.08`).
- **`M` vs. `N`**:
  - **`M`**: Place **3 fingers** (index, middle, ring) onto the base palm.
  - **`N`**: Place **2 fingers** (index, middle) onto the base palm while curling the ring finger tightly (`d(ring, middle) - d(ring, pinky) >= 0.17`).
- **Two-Hand ISL `I` & `U`**:
  - **`I` (2-hand)**: Dominant index tip touches the middle fingertip of the base hand (`d <= 0.10`).
  - **`U` (2-hand)**: Dominant index tip touches the extended pinky fingertip of the open base hand (`d <= 0.12`).

#### One-Hand Letters & Digits (`0–9`)
- **`I` (1-hand)**: Extend **only the pinky finger** upward while folding index, middle, and ring fingers (distinguishes clearly from digit `1`).
- **`L` vs. `1`**:
  - **`L`**: Point index finger straight up and extend thumb wide outward at $90^\circ$ (`thumb_spread >= 0.18`).
  - **`1`**: Point index finger straight up with thumb folded tightly across the fist.
- **`C` vs. `0`**:
  - **`C`**: Form an open curved arc with noticeable gap between thumb tip and index tip (`d_th_idx >= 0.20`).
  - **`0`**: Close fingers into an `O`/fist (`0` extended non-thumb fingers).
- **`U` (1-hand)**:
  - **Format A (Cup shape)**: Thumb and index extended upward in a wide `U` (`th_elevated`, `d(thumb, middle_mcp) >= 0.18` or `thumb_spread >= 0.20`), middle/ring/pinky curled.
  - **Format B (Parallel fingers)**: Index and middle held straight up and pressed tightly side-by-side (`d(index, middle) <= 0.065`).
- **`V` vs. `2`**:
  - **`V`**: Extend index and middle fingers with a **clear, wide V-gap** (`d(index, middle) >= 0.125` and `spread_ratio >= 1.70` relative to knuckle width, or `>= 0.150` and `>= 1.50`).
  - **`2`**: Extend index and middle fingers closer together with thumb folded over the ring finger (`d(thumb, ring) < 0.150`).
- **`W` vs. `6`**:
  - **`W` (1-hand / 2-hand)**: Single-hand `W` extends index, middle, and ring fingers upward with the thumb kept clear of the pinky (`d(thumb, pinky) > 0.048`); standard two-hand ISL `W` interlocks fingers of both hands.
  - **`6`**: Extend index, middle, and ring fingers while **touching the thumb tip to the pinky tip**.
- **Digits `3`–`9` (Chirality-Invariant — works equally on Left or Right hand)**:
  - **`3`**: Index + middle extended with **thumb extended outward** (`d(thumb, ring) >= 0.150`).
  - **`4` vs `5`**: All 4 non-thumb fingers extended; **`4`** tucks thumb across palm (`d(thumb, middle_mcp) < 0.148`), **`5`** spreads thumb wide (`>= 0.148`).
  - **`6`, `7`, `8`, `9`**: Exactly 3 fingers extended while the 4th finger touches the thumb tip — **Pinky (`6`)**, **Ring (`7`)**, **Middle (`8`)**, **Index (`9`)**.

---

## Dataset Preparation & Training Pipeline

If you only want to run SignScribe, **`models/classifier.pt` is already included** and no training is required. Follow the steps below if you want to rebuild the dataset, add custom signs, or retrain the BiLSTM model.

All training samples are stored as NumPy arrays of shape **`(30, 126)`** (`float32`) inside `data/raw/<LABEL>/` (ignored by git via `.gitignore`).

### 1. Convert Kaggle ISL Word Videos

Download and extract the 61-word ISL video dataset ([`prasadshet/indian-sign-language-video-dataset`](https://www.kaggle.com/datasets/prasadshet/indian-sign-language-video-dataset)), then run:

```bash
python scripts/convert_video_dataset.py --input <path_to_extracted_ISL_Videos>
```

Options:
- `--input` *(required)*: Root folder containing title-cased class subfolders (`Bear/`, `Good Morning/`, `Thank you/`, etc.).
- `--output`: Output directory (default: `data/raw`).
- `--max-per-class`: Limit videos processed per class (`0` = all; use `5` for a quick test).

Each video is downsampled to `25 FPS` and converted through `HandTracker` into sliding `(30, 126)` `.npy` windows with `50%` overlap (`<LABEL>_kaggle_<NNNN>.npy`).

### 2. Convert Kaggle ISL Alphabet Landmarks CSV

Download the pre-extracted static ISL landmarks CSV ([`eraakash/indian-sign-language-hand-landmarks-dataset`](https://www.kaggle.com/datasets/eraakash/indian-sign-language-hand-landmarks-dataset)), then run:

```bash
python scripts/convert_csv_landmarks.py --input <path_to_isl_landmarks.csv>
```

Options:
- `--input` *(required)*: Path to CSV file containing landmark coordinates and label column (`A–Z` or `0–25`).
- `--output`: Output directory (default: `data/raw`).
- `--max-per-class`: Max rows converted per class (`0` = all; use `100` for a quick test).

Each static coordinate row is tiled `30` times with slight per-frame Gaussian jitter (`std=0.002`) into `(30, 126)` `.npy` windows (`<LABEL>_csv_<NNNN>.npy`).

### 3. Record Custom Gestures via Webcam

Use the interactive recorder (`src/buffering/data_recorder.py`) to record digits (`0–9`), custom letters, or additional word samples directly from your webcam:

```bash
python -m src.buffering.data_recorder
```

Workflow & Keys:
- **`n`** — Select label (by vocabulary index or typing uppercase name, e.g., `0`, `A`, `HELLO`).
- **`s`** — Set signer ID (default `signer_01`, saved as `<LABEL>_<SIGNER>_<NNN>.npy`).
- **`r`** — Start recording (`3.0 s` countdown overlay followed by `30`-frame / `1.2 s` capture with live progress bar).
- **`d`** — Print per-label sample counts on disk.
- **`q`** — Quit and print session summary.

### 4. Train the BiLSTM Classifier Locally (CPU)

1. Verify dataset shapes and label consistency:
   ```bash
   python -m src.preflight --strict
   ```
2. Train the classifier:
   ```bash
   python -m src.classifier.train --epochs 50 --batch-size 32 --lr 0.001 --patience 10
   ```

What `src.classifier.train` does:
- Splits original `.npy` samples `80% train / 10% val / 10% test` (`seed=42`).
- Applies **4× on-the-fly data augmentation** (`_AugmentedSubset`) strictly to the training split:
  1. Horizontal x-coordinate mirroring (`1.0 - x`)
  2. Uniform scale jitter (`[0.85, 1.15]` on non-zero landmarks)
  3. Temporal frame shift (`-3` to `+3` frames)
  4. Gaussian coordinate noise (`std=0.01` on non-zero landmarks)
- Trains `GestureClassifier` with `CrossEntropyLoss`, `Adam`, `ReduceLROnPlateau(factor=0.5, patience=5)`, and early stopping (`patience=10`), saving the lowest-validation-loss checkpoint to `models/classifier.pt`.
- Evaluates the best checkpoint on the held-out test split and prints **Test Loss, Accuracy, Weighted Precision, Recall, F1 Score, and per-class Classification Report**, plus a CPU training benchmark estimate.

### 5. Optional Google Colab GPU Training

If you want faster GPU training (`T4`) on large datasets, use [`colab/llm_finetune.ipynb`](colab/llm_finetune.ipynb):
1. Compress your local raw dataset:
   ```bash
   python -c "import shutil; shutil.make_archive('data_raw', 'zip', 'data', 'raw')"
   ```
2. Upload `colab/llm_finetune.ipynb` to Google Colab (`Runtime > Change runtime type > T4 GPU`).
3. Run Cells 1–2 to upload/extract `data_raw.zip` (or mount Google Drive) and **Section A** to train `GestureClassifier` and download `classifier.pt` into `models/classifier.pt`.

> **Note:** **Section B** of `colab/llm_finetune.ipynb` contains an optional experimental `t5-small` + PEFT LoRA gloss-to-sentence training workflow. In the live local CPU application, heavy seq2seq LLM decoding has been intentionally replaced by the zero-latency deterministic `SignTextGenerator`.

---

## Model Specs & Performance

### Classifier & Checkpoint (`models/classifier.pt`)

| Metric / Parameter | Value | Source |
| --- | --- | --- |
| **Architecture** | `LayerNorm(126)` → 2-Layer BiLSTM (`hidden=128`) → `Dropout(0.3)` → `Linear(256, 97)` | [`src/classifier/model.py`](src/classifier/model.py) |
| **Trainable Parameters** | `682,589` | `GestureClassifier.count_parameters()` |
| **Checkpoint File Size** | `2.61 MB` (`2,735,866` bytes) | `models/classifier.pt` |
| **Best Saved Epoch** | Epoch `42` | `models/classifier.pt` |
| **Validation Accuracy** | `99.41%` (`0.9941`) | `models/classifier.pt` |
| **Validation Loss** | `0.0201` | `models/classifier.pt` |
| **Trained Classes** | `97` (`26` letters + `10` digits + `61` ISL words) | `src/config.py` / `models/classifier.pt` |

### CPU Latency Budget & Measured Inference (`src/config.py` & Local CPU Benchmark)

| Pipeline Stage | Target Budget | Measured Notes |
| --- | :---: | --- |
| **Frame Interval Target** | `40 ms` (`25 FPS`) | `TARGET_FPS = 25` (`WINDOW_SIZE = 30` frames = `1.2 s`) |
| **MediaPipe Hands (`model_complexity=1`)** | `22 ms` | `~21 ms` mean measured on Intel i7 (per `src/config.py`) |
| **Sliding Window Buffering** | `1 ms` | `numpy` stack & array slicing |
| **BiLSTM Inference (`GesturePredictor.predict`)** | `5 ms` budget *(batched 4/6 hyps: ~12–14 ms)* | Measured warmed CPU latency: `~12.5 ms` (1-hand, 6 hyps) / `~13.7 ms` (2-hand, 4 hyps) |
| **Text Assembly (`SignTextGenerator`)** | `2 ms` | Deterministic Python string assembly |

---

## Project Structure

```text
SignScribe/
├── README.md                          # Complete documentation & step-by-step guides
├── requirements.txt                   # CPU-only pinned dependencies
├── run_live.py                        # Fast native OpenCV desktop application
├── colab/
│   └── llm_finetune.ipynb             # Colab T4 GPU BiLSTM trainer (+ optional T5 LoRA section)
├── data/
│   ├── raw/                           # Gesture samples (.npy, shape (30, 126), gitignored)
│   └── processed/                     # Placeholder directory for intermediate data
├── models/
│   └── classifier.pt                  # Pre-trained 97-class BiLSTM weights (2.61 MB)
├── scripts/
│   ├── convert_csv_landmarks.py       # Kaggle A–Z CSV landmarks → (30, 126) .npy converter
│   └── convert_video_dataset.py       # Kaggle ISL word MP4 videos → (30, 126) .npy converter
└── src/
    ├── __init__.py
    ├── config.py                      # Central constants, paths, budgets, 97-class VOCAB
    ├── preflight.py                   # Read-only dataset & checkpoint verification CLI
    ├── capture/
    │   ├── __init__.py
    │   └── hand_tracker.py            # MediaPipe wrapper, NMS deduplication & latency diagnostic
    ├── buffering/
    │   ├── __init__.py
    │   ├── sliding_window.py          # Hand-gated 30-frame buffer with 50% overlap & idle reset
    │   └── data_recorder.py           # Interactive webcam dataset recorder CLI
    ├── classifier/
    │   ├── __init__.py
    │   ├── model.py                   # GestureClassifier PyTorch BiLSTM module
    │   ├── dataset.py                 # GestureDataset, 80/10/10 splitter & 4× augmentations
    │   ├── train.py                   # CPU training loop, early stopping & test metrics
    │   └── inference.py               # Dual-chirality batched inference & geometric rules
    ├── text_generator/
    │   ├── __init__.py
    │   └── generator.py               # SignTextGenerator (fingerspelling + word formatting)
    └── demo/
        ├── __init__.py
        └── app.py                     # Interactive Streamlit web dashboard
```

---

## Troubleshooting

- **`Cannot open webcam at index 0`**:
  - Close other apps using your camera (Zoom, Teams, Discord, Camera app, or another terminal running `run_live.py`/`app.py`).
  - In Streamlit, adjust **Webcam Index** (`0–4`) in the sidebar.
- **`No classifier checkpoint found at models/classifier.pt`**:
  - Confirm `models/classifier.pt` exists, or train a new checkpoint using `python -m src.classifier.train`.
- **Two-hand letters (`A, B, D, E, F, G, H, J, K, M, N, P, Q, R, S, T, W, X, Y, Z`) not recognized with one hand**:
  - Make sure **both** hands are clearly visible inside the camera frame (`Hands: 2` shown in green on the HUD). In single-hand mode, strictly two-hand letters are intentionally masked out to prevent false detections (though `W` also supports explicit single-hand 3-finger recognition).
- **Unexpected word predictions while fingerspelling letters**:
  - Ensure **Letters & Numbers (Fingerspelling)** mode is selected in the Streamlit sidebar, or press `m` in `run_live.py` until `[Chars Only]` is active.
- **Repeating the same character (`"OO"`, `"LL"`)**:
  - Sign the letter until it appears, briefly drop your hand out of view (`Idle`) or sign another gesture, then sign the letter again.
- **`torch==2.4.1+cpu` fails during `pip install -r requirements.txt`**:
  - Run `pip install torch==2.4.1+cpu --index-url https://download.pytorch.org/whl/cpu` first, then run `pip install -r requirements.txt`.

---

## License

MIT License. Designed and developed for assistive technology and accessible real-time sign language communication.
