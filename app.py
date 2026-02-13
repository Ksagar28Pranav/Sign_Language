"""
Flask app for sign language detection web interface.
Serves the frontend and /api/predict for camera frames.
"""

import base64
import json
import os
import pickle
import threading
import numpy as np
import cv2

from flask import Flask, request, jsonify, send_from_directory

# Project root (parent of app.py)
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "sign_data")
CONFIG_PATH = os.path.join(DATA_DIR, "config.json")
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
SCALER_PATH = os.path.join(DATA_DIR, "scaler.pkl")
CLASS_NAMES_PATH = os.path.join(DATA_DIR, "class_names.json")

app = Flask(__name__, static_folder="static", static_url_path="")

# Loaded at startup; lock for thread-safe predict
_model = None
_scaler = None
_class_names = None
_two_hands = False
_detector = None
_predict_lock = threading.Lock()


def load_model():
    global _model, _scaler, _class_names, _two_hands, _detector
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_NAMES_PATH):
        return False
    with open(MODEL_PATH, "rb") as f:
        _model = pickle.load(f)
    with open(CLASS_NAMES_PATH, "r") as f:
        _class_names = json.load(f)
    _scaler = None
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "rb") as f:
            _scaler = pickle.load(f)
    _two_hands = False
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            _two_hands = json.load(f).get("two_hands", False)
    # Init MediaPipe and detector
    from sign_language.hands import init_hands, get_hands_detector
    from sign_language.landmarks import extract_landmark_features_from_lists
    init_hands()
    _detector = get_hands_detector(2 if _two_hands else 1)
    return True


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    global _model, _scaler, _class_names, _two_hands, _detector
    if _model is None or _detector is None:
        return jsonify({"error": "Model not loaded"}), 503
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image"}), 400
    try:
        raw = data["image"]
        if "," in raw:
            raw = raw.split(",", 1)[1]
        img_buf = base64.b64decode(raw)
        arr = np.frombuffer(img_buf, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Invalid image"}), 400
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    from sign_language.hands import process_frame
    from sign_language.landmarks import extract_landmark_features_from_lists

    with _predict_lock:
        lm_list, hand_list = process_frame(_detector, rgb)
        feats = extract_landmark_features_from_lists(lm_list, hand_list, two_hands=_two_hands)
    if feats is None:
        return jsonify({"sign": None, "confidence": 0.0})

    X = feats.reshape(1, -1)
    if _scaler is not None:
        X = _scaler.transform(X)
    proba = _model.predict_proba(X)[0]
    idx = int(np.argmax(proba))
    confidence = float(proba[idx])
    sign = _class_names[idx]
    # Ensure sign is always a string (e.g. "0"-"9" for digits, not int)
    sign = str(sign) if sign is not None else None
    return jsonify({"sign": sign, "confidence": confidence})


@app.route("/api/status")
def status():
    return jsonify({
        "model_loaded": _model is not None,
        "two_hands": _two_hands,
    })


@app.route("/api/make_sentence", methods=["POST"])
def make_sentence():
    """Use Ollama to form a short logical sentence from a list of words (letters/numbers)."""
    data = request.get_json() or {}
    words = data.get("words") or []
    lang = data.get("lang", "en")
    if not words:
        return jsonify({"sentence": "", "error": None})
    fallback = " ".join(str(w) for w in words)
    try:
        import ollama
    except ImportError:
        return jsonify({"sentence": fallback, "error": None})
    words_str = ", ".join(str(w) for w in words)
    lang_hint = " in English" if lang == "en" else " in Hindi" if lang == "hi" else " in Marathi" if lang == "mr" else ""
    prompt = (
        f"Using only these words in this order: {words_str}. "
        f"Form one short logical sentence (e.g. a phrase, acronym, or meaningful line). "
        f"Reply with only the sentence{lang_hint}, nothing else. No quotes, no explanation."
    )
    try:
        r = ollama.chat(model="llama3.2", messages=[{"role": "user", "content": prompt}])
        sentence = (r.get("message") or {}).get("content", "").strip().strip('"\'')
        return jsonify({"sentence": sentence or fallback, "error": None})
    except Exception:
        return jsonify({"sentence": fallback, "error": None})


if __name__ == "__main__":
    print("Loading sign language model...")
    if load_model():
        print("Model loaded. Starting server at http://127.0.0.1:5000")
    else:
        print("WARNING: Model not found. Run collect_data.py and train_model.py first.")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
