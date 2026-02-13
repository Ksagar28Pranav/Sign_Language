"""
Train the sign language classifier on collected landmark data.
Uses an ensemble (Random Forest + Gradient Boosting) and feature augmentation for accurate results.
Saves model to sign_data/model.pkl and sign_data/class_names.json.
"""

import json
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = "sign_data"
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
SCALER_PATH = os.path.join(DATA_DIR, "scaler.pkl")
CLASS_NAMES_PATH = os.path.join(DATA_DIR, "class_names.json")

# Augmentation: add this many noisy copies per sample (0 = no augmentation)
AUGMENT_FACTOR = 3
AUGMENT_NOISE_STD = 0.03


def augment_features(X: np.ndarray, y: np.ndarray, noise_std: float = AUGMENT_NOISE_STD, factor: int = AUGMENT_FACTOR):
    """Append augmented samples (feature + small Gaussian noise) for robustness."""
    if factor <= 0:
        return X, y
    X_list, y_list = [X], [y]
    for _ in range(factor - 1):
        noise = np.random.RandomState(42).normal(0, noise_std, size=X.shape).astype(np.float32)
        # Don't add noise to handedness (last feature)
        noise[:, -1] = 0
        X_list.append(X + noise)
        y_list.append(y)
    return np.vstack(X_list), np.concatenate(y_list)


def main():
    data_path = os.path.join(DATA_DIR, "landmarks.npy")
    labels_path = os.path.join(DATA_DIR, "labels.npy")
    config_path = os.path.join(DATA_DIR, "config.json")

    if not os.path.exists(data_path) or not os.path.exists(labels_path):
        print("No data found. Run collect_data.py first to record sign samples.")
        return

    X = np.load(data_path).astype(np.float32)
    y = np.load(labels_path)

    with open(config_path, "r") as f:
        config = json.load(f)
    class_names = config["signs"]

    n_classes = len(np.unique(y))
    if n_classes < 2:
        print("Need at least 2 different sign classes. Collect more data.")
        return
    if len(X) < 20:
        print("Need more samples (at least ~20). Collect more data.")
        return

    # Augment data for better accuracy
    X_aug, y_aug = augment_features(X, y)
    print(f"Training on {len(X)} original + {len(X_aug) - len(X)} augmented = {len(X_aug)} samples, {n_classes} classes")
    if n_classes >= 36:
        print("  (Digits 0-9 are classes 26-35. Ensure you collected them with number keys 0-9 in collect_data.)")

    # Scale features for Gradient Boosting (helps accuracy)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_aug)

    # Ensemble: Random Forest + Gradient Boosting for accurate sign language detection
    rf = RandomForestClassifier(n_estimators=150, max_depth=18, min_samples_leaf=2, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb)],
        voting="soft",
        weights=[1, 1],
    )

    # Cross-validation
    scores = cross_val_score(ensemble, X_scaled, y_aug, cv=4)
    print(f"Cross-validation accuracy: {scores.mean():.2%} (+/- {scores.std() * 2:.2%})")

    # Train/val split for a clear validation metric
    X_train, X_val, y_train, y_val = train_test_split(X_scaled, y_aug, test_size=0.2, stratify=y_aug, random_state=42)
    ensemble.fit(X_train, y_train)
    val_acc = ensemble.score(X_val, y_val)
    print(f"Validation accuracy: {val_acc:.2%}")

    # Refit on full (augmented) data for production
    ensemble.fit(X_scaled, y_aug)

    # Save model and scaler (detect_realtime will load both)
    import pickle
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(ensemble, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f, indent=2)

    print(f"Model saved to {MODEL_PATH}")
    print(f"Scaler saved to {SCALER_PATH}")
    print(f"Class names saved to {CLASS_NAMES_PATH}")


if __name__ == "__main__":
    main()
