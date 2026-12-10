#!/usr/bin/env python3
# dataset_pipeline/step2_augment.py
# ─────────────────────────────────────────────────────────────────────────────
# Augments the downloaded dataset with:
#   1. Your own webcam samples (most important — your hand, your camera)
#   2. Synthetic augmentation (jitter, scale, rotation of landmarks)
#
# Why augment?
#   The online dataset was recorded by different people in different conditions.
#   Adding YOUR OWN samples for each gesture dramatically improves accuracy
#   because the model learns your specific hand shape and camera angle.
#
# Run: python dataset_pipeline/step2_augment.py
# ─────────────────────────────────────────────────────────────────────────────

import os, sys, json, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR      = os.path.join(PIPELINE_DIR, "raw_data")
AUG_DIR      = os.path.join(PIPELINE_DIR, "augmented_data")
os.makedirs(AUG_DIR, exist_ok=True)

WEBCAM_SAMPLES_PER_CLASS = 40   # collect 40 YOUR samples per gesture
SYNTH_COPIES             = 8    # generate 8 synthetic copies per real sample

TARGET_GESTURES = {
    "hello":   "Open palm, all 5 fingers spread wide, facing camera",
    "yes":     "Thumbs UP — fist with thumb pointing straight up",
    "no":      "Closed fist — all fingers and thumb curled in tight",
    "thanks":  "Peace/V sign — index + middle up, others curled",
    "help":    "Thumbs up, raise your whole hand upward",
    "stop":    "4 fingers straight up together, thumb tucked in",
    "good":    "Open palm (same as hello) — hold still, move right",
    "bad":     "Thumbs DOWN — fist with thumb pointing at floor",
    "ok":      "Touch thumb tip to index tip (circle), 3 fingers up",
    "please":  "Open flat palm (like hello) held steady",
}


# ─────────────────────────────────────────────────────────────────────────────
# WEBCAM COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

def collect_webcam_samples():
    """Collect YOUR hand landmark samples using the webcam."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = os.path.join(
        os.path.dirname(PIPELINE_DIR),
        "sign_to_text", "hand_landmarker.task"
    )
    if not os.path.exists(model_path):
        print(f"ERROR: hand_landmarker.task not found at {model_path}")
        print("Run 'python main.py' once to auto-download it.")
        return {}

    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    lmk = mp_vision.HandLandmarker.create_from_options(opts)

    webcam_data = {}
    cap = cv2.VideoCapture(0)

    for gesture, description in TARGET_GESTURES.items():
        existing_file = os.path.join(AUG_DIR, f"webcam_{gesture}.npy")
        if os.path.exists(existing_file):
            existing = np.load(existing_file)
            print(f"[Webcam] {gesture}: already have {len(existing)} samples, skipping.")
            webcam_data[gesture] = existing.tolist()
            continue

        print(f"\n{'─'*50}")
        print(f"  Gesture: {gesture.upper()}")
        print(f"  How to sign it: {description}")
        print(f"  Collect {WEBCAM_SAMPLES_PER_CLASS} samples")
        print(f"  SPACE = record  |  Q = skip")
        print(f"{'─'*50}")

        samples   = []
        countdown = 3

        while countdown > 0:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Get ready: {gesture.upper()}",
                        (30, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,220,255), 2)
            cv2.putText(frame, description[:50],
                        (20, 90), cv2.FONT_HERSHEY_PLAIN, 1.2, (200,200,200), 1)
            cv2.putText(frame, f"Starting in {countdown}...",
                        (30, 140), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0,255,120), 2)
            cv2.imshow("Data Collection", frame)
            if cv2.waitKey(1000) & 0xFF == ord('q'):
                break
            countdown -= 1

        while len(samples) < WEBCAM_SAMPLES_PER_CLASS:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            # Run landmark detection
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = lmk.detect(mp_img)

            has_hand = bool(result.hand_landmarks)

            if has_hand:
                for hand_lm in result.hand_landmarks:
                    for lm in hand_lm:
                        cv2.circle(frame,
                                   (int(lm.x*w), int(lm.y*h)),
                                   4, (0,255,100), -1)

            # HUD
            cv2.putText(frame, f"{gesture.upper()}",
                        (10, 40), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0,220,255), 2)
            cv2.putText(frame, description[:45],
                        (10, 75), cv2.FONT_HERSHEY_PLAIN, 1.1, (180,180,180), 1)
            status = "Hand detected" if has_hand else "No hand"
            col    = (0,255,100) if has_hand else (0,80,255)
            cv2.putText(frame, status,
                        (10, 110), cv2.FONT_HERSHEY_PLAIN, 1.3, col, 2)
            cv2.putText(frame, f"Collected: {len(samples)}/{WEBCAM_SAMPLES_PER_CLASS}",
                        (10, 145), cv2.FONT_HERSHEY_PLAIN, 1.3, (255,255,255), 1)
            cv2.putText(frame, "SPACE=record  Q=skip gesture",
                        (10, frame.shape[0]-15),
                        cv2.FONT_HERSHEY_PLAIN, 1.1, (120,120,120), 1)
            cv2.imshow("Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and has_hand:
                feats = _extract(result.hand_landmarks[0], w, h)
                samples.append(feats)
                print(f"  Recorded {len(samples)}/{WEBCAM_SAMPLES_PER_CLASS}", end='\r')
                time.sleep(0.12)
            elif key == ord('q'):
                print(f"\n  Skipping {gesture}")
                break

        if samples:
            arr = np.array(samples, dtype=np.float32)
            np.save(existing_file, arr)
            webcam_data[gesture] = samples
            print(f"\n  Saved {len(samples)} samples for '{gesture}'")

    cap.release()
    cv2.destroyAllWindows()
    lmk.close()
    return webcam_data


def _extract(hand_landmarks, w, h):
    """Extract 63-dim feature vector from MediaPipe landmarks."""
    lm = np.array([[l.x*w, l.y*h] for l in hand_landmarks], dtype=np.float32)
    wrist = lm[0]
    rel   = (lm - wrist).flatten()
    dists = np.linalg.norm(lm - wrist, axis=1)
    return np.concatenate([rel, dists]).tolist()


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def augment_sample(features, n_copies=8):
    """
    Generate synthetic copies of one feature vector by applying:
    - Small random translation (simulates hand position variation)
    - Small random scale     (simulates distance from camera)
    - Small random noise     (simulates detection jitter)
    """
    feat = np.array(features, dtype=np.float32)
    copies = []
    for _ in range(n_copies):
        aug = feat.copy()

        # Jitter coordinates (first 42 values are x,y pairs)
        aug[:42] += np.random.normal(0, 0.008, 42)

        # Scale (multiply relative coords by factor near 1.0)
        scale = np.random.uniform(0.90, 1.10)
        aug[:42] *= scale
        aug[42:] *= scale   # distances too

        # Tiny rotation of the (x,y) pairs
        angle = np.random.uniform(-0.15, 0.15)   # radians (~8 degrees max)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        xy = aug[:42].reshape(21, 2)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        xy  = (rot @ xy.T).T
        aug[:42] = xy.flatten()

        copies.append(aug.tolist())
    return copies


def apply_augmentation(X, y):
    """Apply synthetic augmentation to the whole dataset."""
    X_aug, y_aug = list(X), list(y)
    print(f"[Augment] Original: {len(X)} samples")

    for feat, label in zip(X, y):
        synth = augment_sample(feat, SYNTH_COPIES)
        X_aug.extend(synth)
        y_aug.extend([label] * len(synth))

    X_aug = np.array(X_aug, dtype=np.float32)
    y_aug = np.array(y_aug)
    print(f"[Augment] After augmentation: {len(X_aug)} samples")
    return X_aug, y_aug


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  STEP 2 — Augment Dataset")
    print("=" * 55)

    # Load online dataset
    X_online = y_online = None
    x_path = os.path.join(RAW_DIR, "dataset_X.npy")
    y_path = os.path.join(RAW_DIR, "dataset_y.npy")

    if os.path.exists(x_path):
        X_online = np.load(x_path, allow_pickle=True)
        y_online = np.load(y_path, allow_pickle=True)
        print(f"[Step2] Online data: {X_online.shape}")
    else:
        print("[Step2] No online dataset found. Run step1 first.")
        print("        Continuing with webcam-only data...")

    # Collect webcam samples
    print("\n[Step2] Starting webcam collection for YOUR hand samples...")
    print("        This improves accuracy significantly.\n")
    webcam_data = collect_webcam_samples()

    # Combine online + webcam
    X_all, y_all = [], []

    if X_online is not None:
        X_all.extend(X_online.tolist())
        y_all.extend(y_online.tolist())
        print(f"[Step2] Added {len(X_online)} online samples")

    for gesture, samples in webcam_data.items():
        X_all.extend(samples)
        y_all.extend([gesture] * len(samples))
        print(f"[Step2] Added {len(samples)} webcam samples for '{gesture}'")

    if len(X_all) < 20:
        print("[Step2] ERROR: Not enough data. Need at least 20 samples total.")
        return

    X_all = np.array(X_all, dtype=np.float32)
    y_all = np.array(y_all)

    # Apply synthetic augmentation
    X_aug, y_aug = apply_augmentation(X_all, y_all)

    # Save
    out_x = os.path.join(AUG_DIR, "augmented_X.npy")
    out_y = os.path.join(AUG_DIR, "augmented_y.npy")
    np.save(out_x, X_aug)
    np.save(out_y, y_aug)

    counts = {w: int((y_aug==w).sum()) for w in sorted(set(y_aug))}
    print(f"\n[Step2] Final dataset per class: {counts}")
    print(f"[Step2] Total: {len(X_aug)} samples, {len(set(y_aug))} classes")
    print(f"[Step2] Saved → {out_x}")

    print("\n✓ Step 2 complete!")
    print("  Next: python dataset_pipeline/step3_train.py")


if __name__ == "__main__":
    main()
