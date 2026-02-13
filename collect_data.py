"""
Collect hand landmark data for sign language gestures.
Show a sign to the camera, then press the key for the corresponding class to record samples.
"""

import cv2
import json
import numpy as np
import os
from sign_language.landmarks import extract_landmark_features_from_lists, get_landmark_dim
from sign_language.hands import init_hands, get_hands_detector, process_frame, draw_landmarks
try:
    from sign_language.ollama_data import is_available, validate_dataset_tips
except ImportError:
    def is_available():
        return False
    def validate_dataset_tips():
        return None

# Default signs you can customize
DEFAULT_SIGNS = ["A", "B", "C", "Hello", "Thanks", "Yes", "No", "Stop"]
DATA_DIR = "sign_data"
SAMPLES_PER_CLASS = 80  # Number of frames to record per sign


def main():
    api = init_hands()
    print(f"Using MediaPipe API: {api}")

    os.makedirs(DATA_DIR, exist_ok=True)
    config_path = os.path.join(DATA_DIR, "config.json")

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)
        signs = config["signs"]
        two_hands = config.get("two_hands", False)
        print(f"Loaded {len(signs)} signs. Mode: {'2 hands (ISL)' if two_hands else '1 hand'}")
    else:
        signs = DEFAULT_SIGNS.copy()
        two_hands = False
        with open(config_path, "w") as f:
            json.dump({"signs": signs, "two_hands": two_hands}, f, indent=2)
        print(f"Created config with signs: {signs}")

    hands = get_hands_detector(2 if two_hands else 1)

    # Load existing data if any (use lists so we can append)
    data_path = os.path.join(DATA_DIR, "landmarks.npy")
    labels_path = os.path.join(DATA_DIR, "labels.npy")
    expected_dim = get_landmark_dim(two_hands=two_hands)
    if os.path.exists(data_path):
        X = np.load(data_path).tolist()
        y = np.load(labels_path).tolist()
        # Ensure all vectors match current mode (64 vs 128) so we can append and save
        if X:
            first_len = len(X[0]) if hasattr(X[0], "__len__") else 0
            if first_len != expected_dim:
                if first_len == 64 and expected_dim == 128:
                    X = [np.concatenate([np.asarray(x).flatten(), np.zeros(64, dtype=np.float32)]) for x in X]
                elif first_len == 128 and expected_dim == 64:
                    X = [np.asarray(x).flatten()[:64].astype(np.float32) for x in X]
                else:
                    X, y = [], []
                    print("Existing data has different feature size; starting fresh for this session.")
        counts = {s: int(np.sum(np.array(y) == i)) for i, s in enumerate(signs)}
    else:
        X = []
        y = []
        counts = {s: 0 for s in signs}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    current_class = 0
    collecting = False
    collect_count = 0

    if is_available():
        tips = validate_dataset_tips()
        if tips:
            print("Ollama tips for better data:\n" + tips + "\n")
    has_letters_and_digits = len(signs) >= 36  # A–Z + 0–9
    print("Controls:")
    if has_letters_and_digits:
        print("  a–z: record for that LETTER (a=A, b=B, ... z=Z)")
        print("  0–9 (number keys): record for that DIGIT sign (0=zero, 1=one, ... 9=nine)")
        print("      Use number keys (top row or numpad) to capture number signs.")
    else:
        print("  0–9: record for sign at that index (0=first, 1=second, ...)")
    print("  n: next class (cycle)")
    print("  s: save and exit")
    print("  q: quit without saving")
    if two_hands:
        print("2-hand mode (ISL): 1 or 2 hands in frame — both work; second hand is padded if missing.\n")
    print(f"Current class: {signs[current_class]} (index {current_class})")
    print(f"Samples per class: {SAMPLES_PER_CLASS}. Current counts: {counts}\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        lm_list, hand_list = process_frame(hands, rgb)

        # Draw hand(s)
        draw_landmarks(frame, lm_list, hands)

        # Collect sample when key is pressed (1 or 2 hands both ok in two_hands mode)
        feats = extract_landmark_features_from_lists(lm_list, hand_list, two_hands=two_hands)
        if collecting and feats is not None:
            X.append(feats)
            y.append(current_class)
            collect_count += 1
            counts[signs[current_class]] = counts.get(signs[current_class], 0) + 1
            if collect_count >= SAMPLES_PER_CLASS:
                collecting = False
                collect_count = 0
                print(f"Recorded {SAMPLES_PER_CLASS} samples for '{signs[current_class]}'.")

        # UI text: show "DIGIT: 0" when on number signs so user knows they're capturing numbers
        mode_text = " [2-HAND MODE]" if two_hands else ""
        is_digit_class = has_letters_and_digits and 26 <= current_class <= 35
        class_label = f"DIGIT: {signs[current_class]}" if is_digit_class else f"Class: {signs[current_class]}"
        cv2.putText(
            frame,
            f"{class_label} ({current_class}){mode_text}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        hands_visible = f"Hands: {len(lm_list)}/2" if two_hands else ""
        cv2.putText(
            frame,
            f"Samples: {counts}" + (f"  |  {hands_visible}" if two_hands else ""),
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        if collecting:
            cv2.putText(
                frame,
                "RECORDING..." + (" (1 or 2 hands)" if two_hands else ""),
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        cv2.imshow("Collect sign data", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            if len(X) > 0:
                # Stack to same-shape array (avoids inhomogeneous shape if any entry differed)
                X_arr = np.stack([np.asarray(x).flatten() for x in X], axis=0).astype(np.float32)
                np.save(data_path, X_arr)
                np.save(labels_path, np.array(y))
                print("Data saved.")
            break
        # Letter keys a–z / A–Z → indices 0–25 (signs A–Z)
        if ord("a") <= key <= ord("z") or ord("A") <= key <= ord("Z"):
            idx = (key - ord("a")) if key >= ord("a") else (key - ord("A"))
            if idx < len(signs):
                current_class = idx
                collecting = True
                collect_count = 0
                print(f"Recording class '{signs[current_class]}'...")
        # Number keys 0–9 (ASCII 48–57): map to digit signs at indices 26–35 when we have A–Z + 0–9
        elif 48 <= key <= 57:
            digit = key - 48
            if has_letters_and_digits and len(signs) >= 36:
                idx = 26 + digit  # signs "0"–"9" at indices 26–35
            else:
                idx = digit
            if idx < len(signs):
                current_class = idx
                collecting = True
                collect_count = 0
                print(f"Recording class '{signs[current_class]}' (index {idx})...")
        if key == ord("n"):
            current_class = (current_class + 1) % len(signs)
            collecting = True
            collect_count = 0
            print(f"Recording class '{signs[current_class]}'...")

    cap.release()
    cv2.destroyAllWindows()
    if hasattr(hands, "close"):
        hands.close()


if __name__ == "__main__":
    main()
