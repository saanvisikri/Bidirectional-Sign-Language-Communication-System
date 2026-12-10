#!/usr/bin/env python3
# dataset_pipeline/step1_download.py
# Downloads pre-extracted hand landmark data from a free online source.
# No video processing needed — landmarks already extracted.
# Run: python dataset_pipeline/step1_download.py

import os, sys, urllib.request, csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR      = os.path.join(PIPELINE_DIR, "raw_data")
os.makedirs(RAW_DIR, exist_ok=True)

# ── What we download ──────────────────────────────────────────────────────────
# The "hand-gesture-recognition-mediapipe" repo (kinivi) provides a CSV of
# MediaPipe landmark data collected from real hands, already labelled.
# URL: github.com/kinivi/hand-gesture-recognition-mediapipe
#
# CSV format per row:  label_index, x0,y0, x1,y1, ... x20,y20  (42 values)
# So total columns = 1 + 42 = 43

CSV_URL  = (
    "https://raw.githubusercontent.com/kinivi/"
    "hand-gesture-recognition-mediapipe/main/"
    "model/keypoint_classifier/keypoint.csv"
)
CSV_PATH = os.path.join(RAW_DIR, "kinivi_landmarks.csv")

# ── Kinivi label index → gesture name ─────────────────────────────────────────
KINIVI_LABELS = {
    0: "open",
    1: "close",
    2: "pointer",
    3: "ok",
    4: "peace",
    5: "peace_inv",
    6: "thumbup",
    7: "thumbdown",
    8: "call",
    9: "stop",
}

# ── Map kinivi names → our app's gesture names ────────────────────────────────
REMAP = {
    "open":      "hello",     # open palm
    "close":     "no",        # fist
    "pointer":   "help",      # index pointing up
    "ok":        "ok",        # ok sign
    "peace":     "thanks",    # peace / V sign
    "thumbup":   "yes",       # thumbs up
    "thumbdown": "bad",       # thumbs down
    "stop":      "stop",      # flat stop hand
    # "peace_inv" and "call" have no direct equivalent — skipped
}


def download_csv():
    if os.path.exists(CSV_PATH) and os.path.getsize(CSV_PATH) > 1000:
        print(f"[Step1] CSV already downloaded: {CSV_PATH}")
        return True
    print(f"[Step1] Downloading from GitHub...")
    print(f"  URL: {CSV_URL}")
    try:
        urllib.request.urlretrieve(CSV_URL, CSV_PATH)
        size = os.path.getsize(CSV_PATH)
        print(f"[Step1] Downloaded {size:,} bytes")
        return True
    except Exception as e:
        print(f"[Step1] Download failed: {e}")
        print("[Step1] Check your internet connection and try again.")
        return False


def parse_csv():
    """
    Parse kinivi CSV into feature arrays.
    Each row: label_idx, x0, y0, x1, y1, ..., x20, y20
    We normalise relative to wrist (landmark 0) and add distances.
    Returns X (n_samples, 63), y (n_samples,) string labels
    """
    X_raw, y_raw = [], []
    bad_rows = 0

    with open(CSV_PATH, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            try:
                label_idx = int(row[0])
                coords    = [float(v) for v in row[1:]]   # 42 values: x0,y0,...
            except (ValueError, IndexError):
                bad_rows += 1
                continue

            if len(coords) != 42:
                bad_rows += 1
                continue

            kinivi_name = KINIVI_LABELS.get(label_idx)
            our_name    = REMAP.get(kinivi_name) if kinivi_name else None
            if our_name is None:
                continue   # skip unmapped gestures

            X_raw.append(coords)
            y_raw.append(our_name)

    print(f"[Step1] Parsed {len(X_raw)} usable samples  ({bad_rows} bad rows skipped)")
    counts = {w: y_raw.count(w) for w in sorted(set(y_raw))}
    print(f"[Step1] Per-class counts: {counts}")
    return np.array(X_raw, dtype=np.float32), np.array(y_raw)


def engineer_features(X_raw):
    """
    X_raw shape: (N, 42) — flat [x0,y0,x1,y1,...x20,y20]
    Returns (N, 63):
      - 42 relative-to-wrist coordinates
      - 21 distances from wrist
    """
    N = len(X_raw)
    # Reshape to (N, 21, 2)
    lm = X_raw.reshape(N, 21, 2)

    wrist = lm[:, 0:1, :]              # (N, 1, 2)
    rel   = (lm - wrist).reshape(N, 42)  # relative coords

    # Distances from wrist
    dists = np.linalg.norm(lm - wrist, axis=2)   # (N, 21)

    X_feat = np.concatenate([rel, dists], axis=1)  # (N, 63)
    print(f"[Step1] Feature matrix: {X_feat.shape}")
    return X_feat.astype(np.float32)


def save(X, y):
    out_x = os.path.join(RAW_DIR, "dataset_X.npy")
    out_y = os.path.join(RAW_DIR, "dataset_y.npy")
    np.save(out_x, X)
    np.save(out_y, y)
    print(f"[Step1] Saved → {out_x}")
    print(f"[Step1] Saved → {out_y}")


def main():
    print("=" * 55)
    print("  STEP 1 — Download & Prepare Dataset")
    print("=" * 55)

    out_x = os.path.join(RAW_DIR, "dataset_X.npy")
    if os.path.exists(out_x):
        X = np.load(out_x)
        y = np.load(os.path.join(RAW_DIR, "dataset_y.npy"), allow_pickle=True)
        print(f"[Step1] Dataset already prepared: X={X.shape}  classes={sorted(set(y))}")
        print("Delete raw_data/dataset_X.npy to re-download.")
        return

    if not download_csv():
        return

    X_raw, y = parse_csv()
    if len(X_raw) < 50:
        print("[Step1] ERROR: Too few samples. Check CSV file.")
        return

    X = engineer_features(X_raw)
    save(X, y)

    print("\n✓ Step 1 complete!")
    print("  Next: python dataset_pipeline/step2_augment.py")


if __name__ == "__main__":
    main()
