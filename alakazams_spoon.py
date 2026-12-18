from collections import deque
import ctypes
import os
import time

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 1. Windows DPI awareness (fixes 125%/150% display scaling mismatch)
# ---------------------------------------------------------------------------
if os.name == "nt":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0
SCREEN_W, SCREEN_H = pyautogui.size()

CALIB_FILE = "calib_data.npz"
VK_F8 = 0x77
VK_ESCAPE = 0x1B

# Tracking / click tuning
DEADZONE_PX = 8.0          # Deadzone measured from cursor -> target (fixes unreachable targets)
MIN_ALPHA = 0.08           # Calm hover smoothing
MAX_ALPHA = 0.38           # Snappy cross-screen jump smoothing
WINK_CLOSE_RATIO = 0.62    # Right eye below 62% of open baseline triggers click
WINK_OPEN_RATIO = 0.75     # Right eye must reopen above 75% to re-arm click
LEFT_OPEN_RATIO = 0.72     # Left eye must stay open (prevents double-blink clicks)
WINK_ASYM_MIN = 0.18       # Required (left% - right%) gap (prevents looking-down false clicks)
FREEZE_ASYM_MIN = 0.13     # Start freezing cursor slightly before click fires
BOTH_CLOSED_RATIO = 0.52   # Freeze cursor during normal two-eye blinks
CLICK_COOLDOWN = 0.45
POST_CLICK_FREEZE = 0.15

# MediaPipe 478-point landmark indices (input frame is already horizontally flipped!)
# Left side of mirrored image = user's physical LEFT eye (33 outer, 133 inner)
LEFT_IRIS = 468
LEFT_OUTER = 33
LEFT_INNER = 133
LEFT_EAR_PAIRS = ((160, 144), (159, 145), (158, 153))

# Right side of mirrored image = user's physical RIGHT eye (362 inner, 263 outer)
RIGHT_IRIS = 473
RIGHT_INNER = 362
RIGHT_OUTER = 263
RIGHT_EAR_PAIRS = ((385, 380), (386, 374), (387, 373))

# Canonical 3D face model (cm) matching the FLIPPED image coordinates:
# +X right, +Y down, +Z away from camera (into head)
POSE_INDICES = [1, 152, 33, 263, 61, 291]
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),      # Nose tip (1)
    (0.0, 6.5, 2.0),      # Chin (152)
    (-4.5, -3.5, 3.0),    # Image-left eye outer corner (33)
    (4.5, -3.5, 3.0),     # Image-right eye outer corner (263)
    (-2.8, 3.0, 2.5),     # Image-left mouth corner (61)
    (2.8, 3.0, 2.5),      # Image-right mouth corner (291)
], dtype=np.float64)


def is_key_down(vk_code):
    """Global Windows key check so F8/ESC work even when another app is focused."""
    if os.name != "nt":
        return False
    return (ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000) != 0


def pt(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float64)


def compute_ear(landmarks, outer_idx, inner_idx, vert_pairs, w, h):
    """Multi-pair Eye Aspect Ratio (more stable than a single vertical lid pair)."""
    width = np.linalg.norm(pt(landmarks, inner_idx, w, h) - pt(landmarks, outer_idx, w, h))
    if width < 5.0:
        return None
    heights = [
        np.linalg.norm(pt(landmarks, bot, w, h) - pt(landmarks, top, w, h))
        for top, bot in vert_pairs
    ]
    return float(np.mean(heights) / width)


def get_features(landmarks, w, h):
    """Returns ([avg_ex, avg_ey, yaw, pitch, tx_norm, ty_norm], left_ear, right_ear) or None."""
    # Image-left eye: 33 (left) -> 133 (right) points +X
    l_iris = pt(landmarks, LEFT_IRIS, w, h)
    l_outer = pt(landmarks, LEFT_OUTER, w, h)
    l_inner = pt(landmarks, LEFT_INNER, w, h)
    l_w = np.linalg.norm(l_inner - l_outer)
    if l_w < 5.0:
        return None
    l_ux = (l_inner - l_outer) / l_w              # +X (right)
    l_uy = np.array([-l_ux[1], l_ux[0]])          # +Y (down)
    l_rel = l_iris - (l_outer + l_inner) / 2.0
    l_ex = np.dot(l_rel, l_ux) / l_w
    l_ey = np.dot(l_rel, l_uy) / l_w

    # Image-right eye: 362 (left) -> 263 (right) points +X
    r_iris = pt(landmarks, RIGHT_IRIS, w, h)
    r_inner = pt(landmarks, RIGHT_INNER, w, h)
    r_outer = pt(landmarks, RIGHT_OUTER, w, h)
    r_w = np.linalg.norm(r_outer - r_inner)
    if r_w < 5.0:
        return None
    r_ux = (r_outer - r_inner) / r_w              # +X (right)
    r_uy = np.array([-r_ux[1], r_ux[0]])          # +Y (down)
    r_rel = r_iris - (r_inner + r_outer) / 2.0
    r_ex = np.dot(r_rel, r_ux) / r_w
    r_ey = np.dot(r_rel, r_uy) / r_w

    avg_ex = 0.5 * (l_ex + r_ex)
    avg_ey = 0.5 * (l_ey + r_ey)
    if abs(avg_ex) > 0.65 or abs(avg_ey) > 0.65:
        return None

    # 3D Head pose via solvePnP
    image_pts = np.array([pt(landmarks, i, w, h) for i in POSE_INDICES], dtype=np.float64)
    cam_matrix = np.array([
        [w, 0.0, w / 2.0],
        [0.0, w, h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    success, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS_3D, image_pts, cam_matrix, np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return None

    tz = float(tvec[2, 0])
    if tz < 8.0 or tz > 300.0:
        return None

    # Wrap-free yaw & pitch from rotated face-forward vector (no RQDecomp3x3 +/-180 jumps)
    rmat, _ = cv2.Rodrigues(rvec)
    fwd = rmat @ np.array([0.0, 0.0, -1.0])
    yaw = float(np.degrees(np.arctan2(fwd[0], -fwd[2])))
    pitch = float(np.degrees(np.arctan2(fwd[1], -fwd[2])))
    if abs(yaw) > 65.0 or abs(pitch) > 50.0:
        return None

    tx_norm = float(tvec[0, 0] / tz)
    ty_norm = float(tvec[1, 0] / tz)

    left_ear = compute_ear(landmarks, LEFT_OUTER, LEFT_INNER, LEFT_EAR_PAIRS, w, h)
    right_ear = compute_ear(landmarks, RIGHT_OUTER, RIGHT_INNER, RIGHT_EAR_PAIRS, w, h)
    if left_ear is None or right_ear is None:
        return None

    features = np.array([avg_ex, avg_ey, yaw, pitch, tx_norm, ty_norm], dtype=np.float64)
    return features, left_ear, right_ear


def draw_centered_text(canvas, text, y, scale=0.75, color=(255, 255, 255), thickness=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(20, (SCREEN_W - tw) // 2)
    cv2.putText(canvas, text, (x, int(y)), font, scale, color, thickness, cv2.LINE_AA)


def collect_burst(cap, face_mesh, target_samples=14, max_reads=30):
    """Flushes stale frames, rejects blinks, and returns 1 clean median feature vector."""
    for _ in range(4):
        cap.read()

    records = []
    for _ in range(max_reads):
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_face_landmarks:
            out = get_features(res.multi_face_landmarks[0].landmark, w, h)
            if out is not None:
                feat, l_ear, r_ear = out
                records.append((0.5 * (l_ear + r_ear), feat, l_ear, r_ear))
        cv2.waitKey(1)
        if len(records) >= target_samples:
            break

    if len(records) < 5:
        return None

    # Keep the top 70% widest-open frames to automatically discard blinks
    records.sort(key=lambda item: item[0], reverse=True)
    keep = max(5, int(np.ceil(len(records) * 0.7)))
    best = records[:keep]

    med_feat = np.median([r[1] for r in best], axis=0)
    l_ears = [r[2] for r in best]
    r_ears = [r[3] for r in best]
    return med_feat, l_ears, r_ears


def build_calibration_steps():
    """27 total points: 20 eye-grid dots (5x4) + 7 head-compensation anchors at center."""
    pad_x = int(SCREEN_W * 0.06)
    pad_y = int(SCREEN_H * 0.08)
    xs = np.linspace(pad_x, SCREEN_W - pad_x, 5, dtype=int)
    ys = np.linspace(pad_y, SCREEN_H - pad_y, 4, dtype=int)

    steps = [
        (int(x), int(y), True, f"Phase 1 ({i + 1}/20): Head still, look at dot & press SPACE")
        for i, (x, y) in enumerate((x, y) for y in ys for x in xs)
    ]

    cx, cy = SCREEN_W // 2, SCREEN_H // 2
    head_prompts = [
        "Phase 2 (1/7): Keep eyes on dot, head STRAIGHT & press SPACE",
        "Phase 2 (2/7): Keep eyes on dot, turn head LEFT & press SPACE",
        "Phase 2 (3/7): Keep eyes on dot, turn head RIGHT & press SPACE",
        "Phase 2 (4/7): Keep eyes on dot, tilt head UP & press SPACE",
        "Phase 2 (5/7): Keep eyes on dot, tilt head DOWN & press SPACE",
        "Phase 2 (6/7): Keep eyes on dot, lean head LEFT & press SPACE",
        "Phase 2 (7/7): Keep eyes on dot, lean head RIGHT & press SPACE",
    ]
    for prompt in head_prompts:
        steps.append((cx, cy, False, prompt))
    return steps


def run_calibration(cap, face_mesh):
    steps = build_calibration_steps()
    X_train, y_train = [], []
    p1_l_ears, p1_r_ears = [], []

    window_name = "Alakazam's Spoon Calibration"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

    thumb_w = min(240, SCREEN_W // 5)
    thumb_h = int(thumb_w * 0.65)
    warn_until = 0.0
    idx = 0

    while idx < len(steps):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        face_ok = False
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            out = get_features(lm, w, h)
            if out is not None:
                face_ok = True
                for iris_idx in (LEFT_IRIS, RIGHT_IRIS):
                    ix, iy = int(lm[iris_idx].x * w), int(lm[iris_idx].y * h)
                    cv2.circle(frame, (ix, iy), 4, (0, 255, 0), -1)

        tx, ty, is_phase1, label = steps[idx]
        canvas = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)

        dot_color = (0, 0, 255) if is_phase1 else (0, 255, 255)
        cv2.circle(canvas, (tx, ty), 20, dot_color, -1)
        cv2.circle(canvas, (tx, ty), 5, (255, 255, 255), -1)

        # Keep instruction text away from the dot
        text_y = SCREEN_H // 2 - 90 if abs(ty - SCREEN_H // 2) < 90 else SCREEN_H // 2
        draw_centered_text(canvas, label, text_y, scale=0.72)

        status_text = "FACE OK" if face_ok else "NO FACE / POSE OUT OF RANGE"
        status_color = (0, 255, 0) if face_ok else (0, 120, 255)
        draw_centered_text(canvas, status_text, text_y + 38, scale=0.6, color=status_color, thickness=1)

        if time.time() < warn_until:
            draw_centered_text(
                canvas, "Capture failed - center face & press SPACE again",
                text_y + 72, scale=0.6, color=(0, 80, 255), thickness=2
            )

        draw_centered_text(canvas, "Press Q or ESC to cancel", SCREEN_H - 35, scale=0.55, color=(170, 170, 170), thickness=1)

        # Live webcam thumbnail placed in the corner opposite the dot
        px = SCREEN_W - thumb_w - 20 if tx < SCREEN_W // 2 else 20
        py = SCREEN_H - thumb_h - 20 if ty < SCREEN_H // 2 else 20
        thumb = cv2.resize(frame, (thumb_w, thumb_h))
        cv2.rectangle(thumb, (0, 0), (thumb_w - 1, thumb_h - 1), status_color, 2)
        canvas[py:py + thumb_h, px:px + thumb_w] = thumb

        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            cv2.destroyWindow(window_name)
            cv2.waitKey(1)
            return None
        elif key == 32:  # SPACE
            # Show visual feedback while capturing burst
            draw_centered_text(canvas, "Capturing...", text_y + 72, scale=0.65, color=(255, 255, 0), thickness=2)
            cv2.imshow(window_name, canvas)
            cv2.waitKey(1)

            result = collect_burst(cap, face_mesh)
            if result is None:
                warn_until = time.time() + 1.5
            else:
                med_feat, l_ears, r_ears = result
                X_train.append(med_feat)
                y_train.append([tx, ty])
                if is_phase1:
                    p1_l_ears.extend(l_ears)
                    p1_r_ears.extend(r_ears)
                idx += 1

    cv2.destroyWindow(window_name)
    cv2.waitKey(1)

    X_arr = np.array(X_train, dtype=np.float64)
    y_arr = np.array(y_train, dtype=np.float64)
    baseline_l = max(0.12, float(np.percentile(p1_l_ears, 75)))
    baseline_r = max(0.12, float(np.percentile(p1_r_ears, 75)))

    np.savez(CALIB_FILE, X_train=X_arr, y_train=y_arr, baseline_l=baseline_l, baseline_r=baseline_r)
    print(f"Saved calibration to {CALIB_FILE} (Baseline EAR L={baseline_l:.2f}, R={baseline_r:.2f})")
    return X_arr, y_arr, baseline_l, baseline_r


def load_calibration():
    if not os.path.exists(CALIB_FILE):
        return None
    try:
        data = np.load(CALIB_FILE)
        X_arr = data["X_train"]
        y_arr = data["y_train"]
        baseline_l = float(data["baseline_l"])
        baseline_r = float(data["baseline_r"])
        if X_arr.ndim != 2 or X_arr.shape[1] != 6 or len(X_arr) < 10:
            return None
        return X_arr, y_arr, baseline_l, baseline_r
    except Exception:
        return None


def fit_models(X_train, y_train):
    """Fits independent RidgeCV models for X and Y and prints Leave-One-Out pixel error."""
    alphas = np.logspace(-2, 3, 30)
    model_x = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    model_y = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    model_x.fit(X_train, y_train[:, 0])
    model_y.fit(X_train, y_train[:, 1])

    ax = float(model_x.named_steps["ridgecv"].alpha_)
    ay = float(model_y.named_steps["ridgecv"].alpha_)

    # True leave-one-out check across the distinct calibration points
    err_x, err_y = [], []
    n = len(X_train)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        mx = make_pipeline(StandardScaler(), Ridge(alpha=ax)).fit(X_train[mask], y_train[mask, 0])
        my = make_pipeline(StandardScaler(), Ridge(alpha=ay)).fit(X_train[mask], y_train[mask, 1])
        err_x.append(abs(mx.predict(X_train[i:i + 1])[0] - y_train[i, 0]))
        err_y.append(abs(my.predict(X_train[i:i + 1])[0] - y_train[i, 1]))

    print(f"Model tuned -> alpha_x={ax:.2f}, alpha_y={ay:.2f}")
    print(f"LOO avg error -> X: {np.mean(err_x):.0f} px, Y: {np.mean(err_y):.0f} px (lower is better)")
    return model_x, model_y


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam (index 0). Close other camera apps and try again.")
        return
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    try:
        calib = None
        if os.path.exists(CALIB_FILE):
            ans = input(f"Saved calibration '{CALIB_FILE}' found. Load it? (y/n): ").strip().lower()
            if ans == "y":
                calib = load_calibration()
                if calib is None:
                    print("Saved file was incompatible; running fresh calibration.")

        if calib is None:
            calib = run_calibration(cap, face_mesh)
            if calib is None:
                print("Calibration cancelled.")
                return

        X_train, y_train, baseline_l, baseline_r = calib
        model_x, model_y = fit_models(X_train, y_train)

        # Live tracking state
        smooth_x, smooth_y = float(SCREEN_W // 2), float(SCREEN_H // 2)
        last_sent_pos = None
        pred_hist = deque(maxlen=3)

        paused = False
        f8_was_down = False
        wink_closed_frames = 0
        wink_open_frames = 0
        wink_armed = True
        last_click_time = 0.0
        freeze_until = 0.0
        click_flash_until = 0.0

        print("--- TRACKING ACTIVE | Right-eye wink = Click | F8 = Pause/Resume | ESC = Quit ---")

        while True:
            # Global hotkeys (work even when another app is focused)
            if is_key_down(VK_ESCAPE):
                print("Stopped via ESC.")
                break
            f8_down = is_key_down(VK_F8)
            if f8_down and not f8_was_down:
                paused = not paused
                last_sent_pos = None
                pred_hist.clear()
                print("PAUSED" if paused else "RESUMED")
            f8_was_down = f8_down

            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            now = time.time()
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                out = get_features(lm, w, h)
                if out is not None:
                    features, left_ear, right_ear = out
                    avg_ex, avg_ey, yaw, pitch = features[0], features[1], features[2], features[3]
                    l_rel = left_ear / baseline_l
                    r_rel = right_ear / baseline_r

                    # Draw iris dots
                    for iris_idx in (LEFT_IRIS, RIGHT_IRIS):
                        ix, iy = int(lm[iris_idx].x * w), int(lm[iris_idx].y * h)
                        cv2.circle(frame, (ix, iy), 3, (0, 255, 0), -1)

                    if not paused:
                        asym = l_rel - r_rel
                        both_closed = (l_rel < BOTH_CLOSED_RATIO and r_rel < BOTH_CLOSED_RATIO)
                        wink_starting = (r_rel < WINK_OPEN_RATIO and asym > FREEZE_ASYM_MIN)
                        is_wink = (
                            r_rel < WINK_CLOSE_RATIO
                            and l_rel > LEFT_OPEN_RATIO
                            and asym > WINK_ASYM_MIN
                        )

                        # Re-arm wink only after right eye clearly reopens
                        if r_rel > WINK_OPEN_RATIO:
                            wink_open_frames += 1
                            if wink_open_frames >= 2:
                                wink_armed = True
                        else:
                            wink_open_frames = 0

                        if is_wink:
                            wink_closed_frames += 1
                            if (
                                wink_armed
                                and wink_closed_frames >= 2
                                and (now - last_click_time) > CLICK_COOLDOWN
                            ):
                                pyautogui.click()
                                last_click_time = now
                                freeze_until = now + POST_CLICK_FREEZE
                                click_flash_until = now + 0.4
                                wink_armed = False
                        else:
                            wink_closed_frames = 0

                        # Move cursor only when not blinking, winking, or in post-click hold
                        if not (both_closed or wink_starting or is_wink or now < freeze_until):
                            feat_2d = features.reshape(1, -1)
                            px = float(np.clip(model_x.predict(feat_2d)[0], 5, SCREEN_W - 6))
                            py = float(np.clip(model_y.predict(feat_2d)[0], 5, SCREEN_H - 6))

                            pred_hist.append((px, py))
                            med_x, med_y = np.median(pred_hist, axis=0)

                            dist = float(np.hypot(med_x - smooth_x, med_y - smooth_y))
                            if dist > DEADZONE_PX:
                                alpha = float(np.interp(dist, [15.0, 220.0], [MIN_ALPHA, MAX_ALPHA]))
                                smooth_x = alpha * med_x + (1.0 - alpha) * smooth_x
                                smooth_y = alpha * med_y + (1.0 - alpha) * smooth_y
                                target_pos = (int(round(smooth_x)), int(round(smooth_y)))
                                if target_pos != last_sent_pos:
                                    pyautogui.moveTo(target_pos[0], target_pos[1])
                                    last_sent_pos = target_pos

                    # Live debug HUD
                    state_txt = "PAUSED (F8)" if paused else "ACTIVE (F8)"
                    state_col = (0, 165, 255) if paused else (0, 255, 0)
                    cv2.putText(frame, state_txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, state_col, 2)
                    cv2.putText(frame, f"Eye: ({avg_ex:+.2f}, {avg_ey:+.2f})", (10, 52),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2)
                    cv2.putText(frame, f"Head Y/P: ({yaw:+.0f}, {pitch:+.0f})", (10, 76),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 2)
                    cv2.putText(frame, f"Open% L:{l_rel * 100:.0f}%  R:{r_rel * 100:.0f}%", (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 255), 2)
                    if now < click_flash_until:
                        cv2.putText(frame, "CLICK!", (10, 140),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
                else:
                    cv2.putText(frame, "POSE OUT OF RANGE", (10, 26),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 120, 255), 2)
            else:
                cv2.putText(frame, "NO FACE DETECTED", (10, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

            cv2.imshow("Webcam Preview", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("p"):
                paused = not paused
                last_sent_pos = None
                pred_hist.clear()

    except pyautogui.FailSafeException:
        print("Stopped via top-left corner failsafe.")
    finally:
        face_mesh.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()