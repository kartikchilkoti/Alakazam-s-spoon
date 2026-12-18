# Alakazam-s-spoon
Control your Windows mouse cursor using only a standard laptop webcam—no infrared hardware, GPU, or paid APIs required.

Alakazam-s-spoon uses **MediaPipe Face Mesh** to extract iris and head-pose geometry, runs a lightweight **27-point two-phase calibration** with **Ridge regression (`RidgeCV`)** to learn your personal eye-to-screen mapping, and triggers left clicks with a **right-eye wink**. Everything runs locally on CPU.

---

## Features

- **Head-Pose Compensated Gaze Tracking:** Combines roll- and scale-invariant iris vectors (measured from rigid eye corners rather than drooping eyelids) with 3D head pose (`cv2.solvePnP`, wrap-free `atan2` yaw/pitch, and normalized head translation `tx/tz`, `ty/tz`).
- **27-Point Two-Phase Calibration:**
  - **Phase 1 (20 red dots, 5 × 4 grid):** Move only your eyes with your head still to map gaze across the screen.
  - **Phase 2 (7 yellow center dots):** Keep your eyes locked on the center dot while shifting/turning your head (straight, left, right, up, down, lean left, lean right) so the model learns to cancel out head motion.
  - Automatically flushes stale webcam frames, filters out blinks (keeps the top 70% widest-open frames), and saves one clean median feature vector per point.
- **Auto-Tuned Regression & Error Readout:** Fits separate `StandardScaler` + `RidgeCV` pipelines for X and Y coordinates and prints your **Leave-One-Out (LOO) average pixel error** immediately after calibration.
- **Smooth & Reachable Cursor Control:** Pairs a 3-frame median buffer with adaptive speed-based smoothing (`MIN_ALPHA = 0.08` for steady hovering, `MAX_ALPHA = 0.38` for fast jumps) and a target-distance deadzone (`8 px`).
- **Right-Eye Wink to Click (Blink-Safe):** Uses a 3-pair Eye Aspect Ratio (EAR) normalized against your personal open-eye baseline from Phase 1. Requires the left eye to stay open, checks left/right asymmetry, re-arms only after reopening, and freezes the cursor during blinks, winks, and a brief post-click hold so clicking never drags the cursor off target.
- **Saved Calibration & Global Hotkeys:** Stores your calibration in `calib_data.npz` so you can skip recalibrating on later runs, enables Windows DPI awareness for 125%–150% scaled screens, and supports global `F8` / `ESC` controls from any active app.

---

## Requirements

- **OS:** Windows 10 / 11 *(DPI awareness and global `F8`/`ESC` hotkeys use Windows APIs; on other OSes, control keys work when the Webcam Preview window is focused.)*
- **Hardware:** Standard built-in or USB webcam (runs comfortably on an 8 GB RAM CPU-only laptop).
- **Python:** **3.11** via Miniconda / Anaconda *(recommended—MediaPipe `0.10.30+` removed the legacy `mp.solutions` API used by this script, and Python 3.14 only provides `0.10.30+`).*

### Python Packages

- `opencv-python`
- `mediapipe<0.10.30`
- `scikit-learn`
- `pyautogui`
- `numpy`

---

## Setup & Installation

Open **Anaconda Prompt (Miniconda3)** and run:

1. **Create and activate a Python 3.11 environment:**
   ```cmd
   conda create -n eyecursor python=3.11 -y
   conda activate eyecursor
   ```
   > **Note:** If Conda stops with `CondaToSNonInteractiveError`, accept the default channel terms once and re-run `conda create`:
   > ```cmd
   > conda tos accept --override-channels --channel [https://repo.anaconda.com/pkgs/main](https://repo.anaconda.com/pkgs/main)
   > conda tos accept --override-channels --channel [https://repo.anaconda.com/pkgs/r](https://repo.anaconda.com/pkgs/r)
   > conda tos accept --override-channels --channel [https://repo.anaconda.com/pkgs/msys2](https://repo.anaconda.com/pkgs/msys2)
   > ```

2. **Navigate to the project folder:**
   ```cmd
   cd eye-cursor
   ```

3. **Install dependencies:**
   ```cmd
   pip install opencv-python "mediapipe<0.10.30" scikit-learn pyautogui numpy
   ```

4. **Verify the install:**
   ```cmd
   python -c "import cv2, mediapipe, sklearn, pyautogui, numpy; print('All good!')"
   ```

---

## Usage

From **Anaconda Prompt** inside the `eye-cursor` folder:

```cmd
conda activate eyecursor
python eye_cursor.py
```

1. **Load or Calibrate:** If `calib_data.npz` already exists, type `y` + **Enter** to jump straight into tracking, or `n` + **Enter** to run a fresh calibration.
2. **Run Calibration (first time):**
   - Wait for the corner webcam thumbnail to show **`FACE OK`** with green dots on your irises.
   - Stare directly at each dot and press **`SPACE`** (first 20 red dots with your head still, then 7 yellow center dots while following the head-movement prompt).
   - Once complete, check the printed `LOO avg error` (lower is better) in the terminal.
3. **Control Your Screen:** Move your eyes and head naturally to steer the cursor. Wink your **right eye** (keeping your left eye open) to trigger a left click.

### Controls

| Action | Control |
| --- | --- |
| **Left Click** | Wink right eye (left eye open) |
| **Pause / Resume** | `F8` (works from any app on Windows), or `p` in Webcam Preview |
| **Quit** | `ESC` (works from any app on Windows), `q` in Webcam Preview, or move mouse to top-left corner (`FAILSAFE`) |
| **Cancel Calibration** | `Q` or `ESC` |

---

## How It Works

```text
Webcam Frame (flipped)
   │
   ▼
MediaPipe Face Mesh (478 landmarks, iris refinement)
   ├── Roll/scale-invariant iris vectors (avg of both eyes)
   ├── 3D head pose via solvePnP → wrap-free yaw, pitch, tx/tz, ty/tz
   └── 3-pair Eye Aspect Ratio (EAR) for both eyes
   │
   ▼
6-Feature Vector: [avg_ex, avg_ey, yaw, pitch, tx_norm, ty_norm]
   │
   ├── Calibration → 27 medians → StandardScaler + RidgeCV (X & Y models)
   └── Live Loop   → 3-frame median → adaptive EMA + 8 px deadzone → pyautogui
```

---

## Tuning Settings

All tunable constants sit at the top of `eye_cursor.py`:

| Constant | Default | What It Controls |
| --- | --- | --- |
| `DEADZONE_PX` | `8.0` | Ignores small target distances under this value to stop hover jitter. |
| `MIN_ALPHA` | `0.08` | Smoothing while hovering slowly (lower = calmer). |
| `MAX_ALPHA` | `0.38` | Smoothing during fast cross-screen jumps (higher = snappier). |
| `WINK_CLOSE_RATIO` | `0.62` | Right-eye openness ratio that triggers a click. Raise (e.g. `0.68`) if winking is too hard; lower (`0.55`) to prevent accidental clicks. |
| `WINK_OPEN_RATIO` | `0.75` | Right-eye openness required to re-arm the next click. |
| `LEFT_OPEN_RATIO` | `0.72` | Minimum left-eye openness required so normal blinks do not click. |
| `WINK_ASYM_MIN` | `0.18` | Minimum `(left% - right%)` gap required to count as a wink (prevents false clicks when looking down). |
| `CLICK_COOLDOWN` | `0.45` | Minimum seconds between consecutive clicks. |
| `POST_CLICK_FREEZE` | `0.15` | Brief cursor freeze after clicking so reopening your eye does not yank the pointer. |

---

## Troubleshooting

- **`AttributeError: module 'mediapipe' has no attribute 'solutions'`**
  You are running Python 3.14 or MediaPipe `0.10.30+`. Activate the Python 3.11 `eyecursor` environment with `mediapipe<0.10.30`.
- **Harmless TensorFlow Lite warnings overwrite the `(y/n)` prompt**
  Messages like `INFO: Created TensorFlow Lite XNNPACK delegate for CPU.` and `inference_feedback_manager.cc:114` print on startup while the prompt waits for input. Click inside the terminal, type `y` or `n`, and press **Enter**.
- **VS Code shows yellow underlines under imports**
  Press `Ctrl + Shift + P` → **Python: Select Interpreter** → select the `eyecursor (3.11)` Conda interpreter.
- **Cursor drifts or misses corners**
  Run a fresh calibration (`n` at startup) in steady front lighting, keep your head genuinely still during Phase 1, and make gentle, clear head turns during Phase 2.
- **Extreme head angles show `POSE OUT OF RANGE`**
  By design, the tracker discards yaw beyond `±65°`, pitch beyond `±50°`, or out-of-bounds iris readings so noisy frames cannot fling the cursor.

---

## Project Structure

```text
eye-cursor/
├── eye_cursor.py     # Main calibration, head-compensated tracking & wink-click script
├── calib_data.npz    # Auto-generated calibration data and eye-open baselines
└── README.md
```

---

## Limitations

A single standard RGB laptop webcam sits above the screen and lacks infrared corneal reflection tracking, so accuracy works best with consistent lighting, moderate head turns, and comfortable viewing distance. Steep downward gazes and sharp head rotations will naturally have more noise than dedicated eye-tracking hardware.
