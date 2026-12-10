#!/usr/bin/env python3
# dataset_pipeline/step4_evaluate.py
# ─────────────────────────────────────────────────────────────────────────────
# Tests your trained model live on your webcam.
# Shows: predicted label, confidence bar, top-3 predictions.
# Run: python dataset_pipeline/step4_evaluate.py
# ─────────────────────────────────────────────────────────────────────────────

import os, sys, pickle
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "ml_model", "model.pkl"
)


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: No model at {MODEL_PATH}")
        print("Run step3 first.")
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def extract_features(hand_landmarks, w, h):
    lm    = np.array([[l.x*w, l.y*h] for l in hand_landmarks], dtype=np.float32)
    wrist = lm[0]
    rel   = (lm - wrist).flatten()
    dists = np.linalg.norm(lm - wrist, axis=1)
    return np.concatenate([rel, dists]).reshape(1, -1)


def draw_confidence_bar(frame, label, conf, top3, x=10, y=60):
    """Draw prediction label + confidence bar + top-3 on frame."""
    # Main prediction
    bar_w = int(conf * 300)
    cv2.rectangle(frame, (x, y),      (x+300, y+22), (40,40,60), -1)
    cv2.rectangle(frame, (x, y),      (x+bar_w, y+22),
                  (0, int(200*conf), int(255*(1-conf))), -1)
    cv2.putText(frame, f"{label.upper()}  {conf*100:.0f}%",
                (x+4, y+16), cv2.FONT_HERSHEY_PLAIN, 1.2, (255,255,255), 1)

    # Top-3
    for i, (lbl, c) in enumerate(top3):
        yy = y + 30 + i*20
        bw = int(c * 200)
        cv2.rectangle(frame, (x, yy), (x+200, yy+16), (30,30,50), -1)
        cv2.rectangle(frame, (x, yy), (x+bw,  yy+16), (60,80,120), -1)
        cv2.putText(frame, f"{lbl[:8]}: {c*100:.0f}%",
                    (x+3, yy+12), cv2.FONT_HERSHEY_PLAIN, 0.9, (180,180,220), 1)


def main():
    print("=" * 55)
    print("  STEP 4 — Live Evaluation")
    print("  Press Q to quit")
    print("=" * 55)

    bundle = load_model()
    if bundle is None:
        return

    model, scaler, le = bundle["model"], bundle["scaler"], bundle["encoder"]
    labels = bundle["labels"]
    print(f"Model loaded. Gestures: {labels}")

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sign_to_text", "hand_landmarker.task"
    )
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    lmk = mp_vision.HandLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(0)

    # Smoothing buffer: hold last N predictions
    smooth_buf = []
    SMOOTH_N   = 6

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = lmk.detect(mp_img)

        prediction = "—"
        conf       = 0.0
        top3       = []

        if result.hand_landmarks:
            for hand_lm in result.hand_landmarks:
                # Draw skeleton
                for lm in hand_lm:
                    cv2.circle(frame, (int(lm.x*w), int(lm.y*h)),
                               4, (0,255,100), -1)

                # Extract + predict
                feats  = extract_features(hand_lm, w, h)
                fs     = scaler.transform(feats)
                probs  = model.predict_proba(fs)[0]
                idx    = int(np.argmax(probs))
                conf   = float(probs[idx])
                prediction = le.classes_[idx]

                # Top-3
                top_idx = np.argsort(probs)[::-1][:3]
                top3    = [(le.classes_[i], float(probs[i])) for i in top_idx]

                # Smoothing
                smooth_buf.append(prediction)
                if len(smooth_buf) > SMOOTH_N:
                    smooth_buf.pop(0)
                # Use most common in buffer
                from collections import Counter
                prediction = Counter(smooth_buf).most_common(1)[0][0]

        # HUD
        cv2.putText(frame, "LIVE EVALUATION — press Q to quit",
                    (10, 30), cv2.FONT_HERSHEY_PLAIN, 1.2, (0,200,255), 1)
        if top3:
            draw_confidence_bar(frame, prediction, conf, top3)
        else:
            cv2.putText(frame, "No hand detected",
                        (10, 60), cv2.FONT_HERSHEY_PLAIN, 1.3, (80,80,120), 1)

        cv2.imshow("Step 4 — Live Evaluation", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    lmk.close()


if __name__ == "__main__":
    main()
