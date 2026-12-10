#!/usr/bin/env python3
# ml_model/train.py
# ─────────────────────────────────────────────────────────────────────────────
# FIXED: Feature extraction now uses normalised landmarks (same as inference).
# This was the root cause of poor ML accuracy — training used pixel coords,
# inference used different scale.
#
# Commands:
#   python ml_model/train.py collect   — collect webcam samples
#   python ml_model/train.py train     — train model
#   python ml_model/train.py test      — quick sanity check
# ─────────────────────────────────────────────────────────────────────────────

import os, sys, time, json, pickle
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_FILE  = os.path.join(os.path.dirname(__file__), "training_data.json")
MODEL_FILE = os.path.join(os.path.dirname(__file__), "model.pkl")

LABELS = [
    "hello", "yes", "no", "thanks", "help",
    "stop",  "please", "good", "bad", "ok",
    "iloveyou", "call_me",
]
SAMPLES_PER_CLASS = 80


def _get_model_path():
    path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "sign_to_text", "hand_landmarker.task"
    )
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run python main.py once to download it.")
        sys.exit(1)
    return path


# ── Feature extraction — SINGLE SOURCE OF TRUTH ───────────────────────────────
# Uses NORMALISED landmark coords (0..1). Must match utils.extract_features().

def extract_features(hand_landmarks_list):
    """
    hand_landmarks_list: list of mediapipe landmark objects (21 items)
    Returns 63-dim float32 numpy array.
    """
    # Use normalised x,y directly — do NOT multiply by image width/height
    lm    = np.array([[l.x, l.y] for l in hand_landmarks_list], dtype=np.float32)
    wrist = lm[0]
    rel   = (lm - wrist).flatten()
    dists = np.linalg.norm(lm - wrist, axis=1)
    return np.concatenate([rel, dists]).astype(np.float32)


def extract_features_from_array(norm_lm):
    """
    norm_lm: (21,2) normalised numpy array.
    Calls the canonical implementation in utils.
    """
    from sign_to_text.utils import extract_features
    return extract_features(norm_lm)


# ── DATA COLLECTION ───────────────────────────────────────────────────────────

GESTURE_DESCRIPTIONS = {
    "hello":    "Open palm — all 5 fingers spread wide facing camera",
    "yes":      "Thumbs UP — fist with thumb pointing straight up",
    "no":       "Closed fist — all fingers and thumb curled in",
    "thanks":   "Peace/V sign — index + middle up, others curled",
    "help":     "Thumb + index finger both up, others curled",
    "stop":     "4 fingers up together, thumb tucked in (flat stop hand)",
    "please":   "Open palm tilted — like hello but fingers together",
    "good":     "Index + middle + ring up, thumb and pinky down",
    "bad":      "Thumbs DOWN — fist with thumb pointing at floor",
    "ok":       "Touch thumb tip to index tip (circle), 3 fingers up",
    "iloveyou": "Thumb + index + pinky up, middle + ring curled",
    "call_me":  "Thumb + pinky up (phone shape), others curled",
}


def collect_data():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=_get_model_path()),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(opts)

    data = {}
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f:
            data = json.load(f)
        print(f"Loaded existing: {sum(len(v) for v in data.values())} samples")

    cap = cv2.VideoCapture(0)

    for label in LABELS:
        existing = len(data.get(label, []))
        needed   = SAMPLES_PER_CLASS - existing
        if needed <= 0:
            print(f"[{label}] Already complete ({existing} samples)")
            continue

        desc = GESTURE_DESCRIPTIONS.get(label, label)
        print(f"\n{'─'*52}")
        print(f"  GESTURE: {label.upper()}")
        print(f"  How:     {desc}")
        print(f"  Need:    {needed} more samples")
        print(f"  SPACE = record  |  Q = skip to next")
        print(f"{'─'*52}")

        # 3-second countdown
        for c in range(3, 0, -1):
            ret, frame = cap.read()
            if not ret: break
            cv2.putText(cv2.flip(frame,1), f"Get ready: {label.upper()} — {c}",
                        (30,60), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0,220,255), 2)
            cv2.putText(cv2.flip(frame,1), desc[:55],
                        (20,100), cv2.FONT_HERSHEY_PLAIN, 1.2, (180,180,180), 1)
            cv2.imshow("Collection", cv2.flip(frame,1))
            cv2.waitKey(1000)

        collected = 0
        samples   = list(data.get(label, []))

        while collected < needed:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_img)
            has    = bool(result.hand_landmarks)

            if has:
                for lm in result.hand_landmarks[0]:
                    cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (0,255,100), -1)

            cv2.putText(frame, f"{label.upper()}",
                        (10,38), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,220,255), 2)
            cv2.putText(frame, "Hand OK" if has else "No hand",
                        (10,72), cv2.FONT_HERSHEY_PLAIN, 1.3,
                        (0,255,100) if has else (0,80,255), 2)
            cv2.putText(frame, f"{existing+collected}/{SAMPLES_PER_CLASS}",
                        (10,104), cv2.FONT_HERSHEY_PLAIN, 1.4, (255,255,255), 1)
            cv2.putText(frame, desc[:50],
                        (10,130), cv2.FONT_HERSHEY_PLAIN, 1.0, (160,160,160), 1)
            cv2.putText(frame, "SPACE=record  Q=skip",
                        (10, h-15), cv2.FONT_HERSHEY_PLAIN, 1.1, (120,120,120), 1)
            cv2.imshow("Collection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and has:
                feat = extract_features(result.hand_landmarks[0]).tolist()
                samples.append(feat)
                collected += 1
                print(f"  {existing+collected}/{SAMPLES_PER_CLASS}", end='\r')
                time.sleep(0.08)
            elif key in (ord('q'), ord('Q'), 27):
                print(f"\n  Skipped {label}")
                break

        data[label] = samples
        with open(DATA_FILE, 'w') as f:
            json.dump(data, f)
        print(f"\n  Saved {len(samples)} samples for '{label}'")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print(f"\nTotal: {sum(len(v) for v in data.values())} samples")
    print("Next: python ml_model/train.py train")


# ── TRAINING ──────────────────────────────────────────────────────────────────

def train_model():
    from sklearn.preprocessing  import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network  import MLPClassifier
    from sklearn.ensemble        import RandomForestClassifier, VotingClassifier
    from sklearn.metrics         import classification_report, confusion_matrix

    if not os.path.exists(DATA_FILE):
        print("No data. Run: python ml_model/train.py collect"); return

    with open(DATA_FILE) as f:
        data = json.load(f)

    X, y = [], []
    for label, samples in data.items():
        for s in samples:
            X.append(s); y.append(label)

    if len(X) < 30:
        print(f"Only {len(X)} samples — need at least 30. Collect more."); return

    print(f"Training on {len(X)} samples, {len(set(y))} classes")
    counts = {l: y.count(l) for l in sorted(set(y))}
    print(f"Per-class: {counts}")

    X  = np.array(X, dtype=np.float32)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
    print(f"Train: {len(X_tr)}  Test: {len(X_te)}")

    # MLP — two layers, early stopping
    print("Training MLP...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation='relu', solver='adam',
        learning_rate_init=0.001,
        max_iter=1000,
        early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=42,
    )
    mlp.fit(X_tr, y_tr)
    mlp_acc = (mlp.predict(X_te) == y_te).mean()
    print(f"MLP accuracy: {mlp_acc*100:.1f}%")

    # Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    rf_acc = (rf.predict(X_te) == y_te).mean()
    print(f"RF  accuracy: {rf_acc*100:.1f}%")

    # Pick best single model (ensemble adds latency on low-end machines)
    if mlp_acc >= rf_acc:
        best_model, best_name, best_acc = mlp, "MLP", mlp_acc
    else:
        best_model, best_name, best_acc = rf, "RandomForest", rf_acc

    print(f"\nBest: {best_name} ({best_acc*100:.1f}%)")

    y_pred = best_model.predict(X_te)
    print("\nClassification Report:")
    print(classification_report(y_te, y_pred, target_names=le.classes_))

    cm = confusion_matrix(y_te, y_pred)
    print("Confusion Matrix:")
    header = f"{'':12s}" + "".join(f"{c[:6]:8s}" for c in le.classes_)
    print(header)
    for i, row in enumerate(cm):
        print(f"{le.classes_[i][:12]:12s}" + "".join(f"{v:8d}" for v in row))

    bundle = {"model": best_model, "scaler": scaler,
               "encoder": le, "labels": le.classes_.tolist()}
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(bundle, f)
    print(f"\nSaved → {MODEL_FILE}")
    print("Run: python main.py")


# ── PREDICTOR (runtime) ───────────────────────────────────────────────────────

class GesturePredictor:
    """
    Loads trained model, predicts gesture from normalised (21,2) landmark array.
    No console prints during prediction — removed to fix lag.
    """

    def __init__(self):
        self._bundle = None
        if os.path.exists(MODEL_FILE):
            try:
                with open(MODEL_FILE, 'rb') as f:
                    self._bundle = pickle.load(f)
                print(f"[ML] Loaded. Labels: {self._bundle['labels']}")
            except Exception as e:
                print(f"[ML] Load failed: {e}")
        else:
            print(f"[ML] No model at {MODEL_FILE} — rule-based mode")

    @property
    def is_ready(self):
        return self._bundle is not None

    def predict(self, norm_lm):
        """
        norm_lm: (21,2) normalised numpy array.
        Returns (word, confidence) — NO console print (prevents lag).
        """
        if not self.is_ready:
            return None, 0.0
        try:
            from sign_to_text.utils import extract_features
            feat   = extract_features(norm_lm).reshape(1, -1)
            feat_s = self._bundle["scaler"].transform(feat)
            probs  = self._bundle["model"].predict_proba(feat_s)[0]
            idx    = int(np.argmax(probs))
            return self._bundle["encoder"].classes_[idx], float(probs[idx])
        except Exception as e:
            print(f"[ML] predict error: {e}")
            return None, 0.0


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "collect": collect_data()
    elif cmd == "train":  train_model()
    elif cmd == "test":
        p = GesturePredictor()
        if p.is_ready:
            fake = np.zeros((21, 2), dtype=np.float32)
            w, c = p.predict(fake)
            print(f"Test: {w} ({c*100:.1f}%)")
    else:
        print("Usage: python ml_model/train.py [collect|train|test]")
