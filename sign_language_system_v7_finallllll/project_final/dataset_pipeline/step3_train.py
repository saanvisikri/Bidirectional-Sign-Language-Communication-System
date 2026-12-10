#!/usr/bin/env python3
# dataset_pipeline/step3_train.py
# ─────────────────────────────────────────────────────────────────────────────
# Trains a robust MLP + Random Forest ensemble on the prepared dataset.
# Saves model to ml_model/model.pkl — auto-picked up by main.py
#
# Run: python dataset_pipeline/step3_train.py
# ─────────────────────────────────────────────────────────────────────────────

import os, sys, pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
AUG_DIR      = os.path.join(PIPELINE_DIR, "augmented_data")
MODEL_OUT    = os.path.join(os.path.dirname(PIPELINE_DIR), "ml_model", "model.pkl")


def load_data():
    x_path = os.path.join(AUG_DIR, "augmented_X.npy")
    y_path = os.path.join(AUG_DIR, "augmented_y.npy")

    if not os.path.exists(x_path):
        # Fall back to raw dataset if augmented not available
        x_path = os.path.join(PIPELINE_DIR, "raw_data", "dataset_X.npy")
        y_path = os.path.join(PIPELINE_DIR, "raw_data", "dataset_y.npy")
        print("[Step3] Using raw dataset (augmented not found)")

    if not os.path.exists(x_path):
        print("[Step3] ERROR: No dataset found.")
        print("Run step1 and step2 first.")
        return None, None

    X = np.load(x_path, allow_pickle=True).astype(np.float32)
    y = np.load(y_path, allow_pickle=True)
    print(f"[Step3] Loaded: X={X.shape}  classes={sorted(set(y))}")
    return X, y


def train(X, y):
    from sklearn.preprocessing   import LabelEncoder, StandardScaler
    from sklearn.model_selection  import train_test_split, StratifiedKFold
    from sklearn.neural_network   import MLPClassifier
    from sklearn.ensemble         import RandomForestClassifier, VotingClassifier
    from sklearn.metrics          import classification_report, confusion_matrix
    from sklearn.pipeline         import Pipeline

    # ── Encode labels ─────────────────────────────────────────────────────────
    le    = LabelEncoder()
    y_enc = le.fit_transform(y)
    print(f"[Step3] Classes: {le.classes_.tolist()}")

    # ── Scale features ────────────────────────────────────────────────────────
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Train / test split (20% test, stratified) ─────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y_enc,
        test_size=0.20,
        random_state=42,
        stratify=y_enc,
    )
    print(f"[Step3] Train: {len(X_tr)}   Test: {len(X_te)}")

    # ── MLP classifier ────────────────────────────────────────────────────────
    # Two hidden layers: 256 → 128
    # ReLU activation, Adam optimizer, early stopping
    print("[Step3] Training MLP...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation='relu',
        solver='adam',
        learning_rate_init=0.001,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=20,
        random_state=42,
        verbose=False,
    )
    mlp.fit(X_tr, y_tr)
    mlp_acc = (mlp.predict(X_te) == y_te).mean()
    print(f"[Step3] MLP accuracy:          {mlp_acc*100:.1f}%")

    # ── Random Forest ─────────────────────────────────────────────────────────
    print("[Step3] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)
    rf_acc = (rf.predict(X_te) == y_te).mean()
    print(f"[Step3] Random Forest accuracy: {rf_acc*100:.1f}%")

    # ── Voting ensemble (soft = average probabilities) ────────────────────────
    print("[Step3] Training Ensemble (MLP + RF)...")
    ensemble = VotingClassifier(
        estimators=[("mlp", mlp), ("rf", rf)],
        voting="soft",
    )
    ensemble.fit(X_tr, y_tr)
    ens_acc = (ensemble.predict(X_te) == y_te).mean()
    print(f"[Step3] Ensemble accuracy:      {ens_acc*100:.1f}%")

    # ── Choose best model ─────────────────────────────────────────────────────
    best_name, best_model, best_acc = max(
        [("MLP", mlp, mlp_acc),
         ("RandomForest", rf, rf_acc),
         ("Ensemble", ensemble, ens_acc)],
        key=lambda x: x[2]
    )
    print(f"\n[Step3] Best model: {best_name} ({best_acc*100:.1f}%)")

    # ── Full classification report ────────────────────────────────────────────
    y_pred = best_model.predict(X_te)
    print("\n[Step3] Classification Report:")
    print(classification_report(y_te, y_pred, target_names=le.classes_))

    # ── Confusion matrix (text) ───────────────────────────────────────────────
    cm = confusion_matrix(y_te, y_pred)
    print("[Step3] Confusion Matrix (rows=actual, cols=predicted):")
    classes = le.classes_
    header  = f"{'':12s}" + "".join(f"{c[:6]:8s}" for c in classes)
    print(header)
    for i, row in enumerate(cm):
        line = f"{classes[i][:12]:12s}" + "".join(f"{v:8d}" for v in row)
        print(line)

    return best_model, scaler, le


def save_model(model, scaler, le):
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    bundle = {
        "model":   model,
        "scaler":  scaler,
        "encoder": le,
        "labels":  le.classes_.tolist(),
    }
    with open(MODEL_OUT, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\n[Step3] Model saved → {MODEL_OUT}")
    print(f"[Step3] Supported gestures: {le.classes_.tolist()}")


def main():
    print("=" * 55)
    print("  STEP 3 — Train Model")
    print("=" * 55)

    X, y = load_data()
    if X is None:
        return

    model, scaler, le = train(X, y)
    save_model(model, scaler, le)

    print("\n✓ Step 3 complete!")
    print("  Run: python main.py")
    print("  The app will auto-load the new model and show 🧠 ML in the corner.")


if __name__ == "__main__":
    main()
