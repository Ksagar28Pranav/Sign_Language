# Real-Time Sign Language Detection

A real-time sign language detection pipeline using **MediaPipe** for hand tracking and an **ensemble classifier** (Random Forest + Gradient Boosting) on hand landmark features. Uses **Ollama** for data tips and optional label validation. You collect your own data for the signs you care about, then train and run detection in real time from your webcam.

## Setup

```bash
pip install -r requirements.txt
```

**Ollama (optional but recommended for data):** Install [Ollama](https://ollama.com), start it (`ollama serve`), and pull a model (e.g. `ollama pull llama3.2`). Then you get dataset tips when collecting data and can run `validate_with_ollama.py`.

## Workflow

### 1. Collect data

Run the data collection script and record samples for each sign:

```bash
python collect_data.py
```

- **0–9** (number keys): Start recording the current sign for that class (e.g. 0 = "A", 1 = "B").
- **n**: Switch to the next class and start recording.
- **s**: Save all collected data and exit.
- **q**: Quit without saving.

Default classes: `A`, `B`, `C`, `Hello`, `Thanks`, `Yes`, `No`, `Stop`.  
Edit `sign_data/config.json` to change the list of signs. Aim for **at least 50–80 samples per sign** for better accuracy.

**Two-hand mode (ISL):** Set `"two_hands": true` in `sign_data/config.json` to use the 2-hand pipeline. It accepts **1 or 2 hands** — if only one hand is visible, the other is padded so the same model works for both. Good for Indian Sign Language and mixed one- and two-hand signs. Feature size is always 128 in this mode. If you switch between 1-hand and 2-hand config, clear old data and recollect so feature dimensions match.

If Ollama is running, you’ll see tips for better data quality when you start collection.

### 2. (Optional) Validate data with Ollama

After collecting, you can get label suggestions and more sign ideas:

```bash
python validate_with_ollama.py
```

This prints dataset tips, sample label checks, and suggested signs to add.

### 3. Train the model

```bash
python train_model.py
```

This trains on `sign_data/landmarks.npy` and `sign_data/labels.npy` with:

- **Ensemble**: Random Forest + Gradient Boosting (voting) for accurate results.
- **Feature scaling** and **augmentation** (noisy copies of samples) for robustness.
- Cross-validation and validation accuracy reported.

Saves:

- `sign_data/model.pkl` – trained classifier  
- `sign_data/scaler.pkl` – feature scaler (used at inference)  
- `sign_data/class_names.json` – label names  

### 4. Run real-time detection

**Desktop:** `python detect_realtime.py` — point your hand at the webcam; predicted sign and confidence are shown. Press **q** to quit.

**Web app (SignBridge):** Run the inclusive, accessible website (camera, output box, English/Hindi/Marathi, text-to-speech):

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser. Click **“Open camera & sign”**, allow camera access, and the predicted sign appears in the output box with optional TTS in your chosen language. The site uses a color-blind friendly theme (blue/amber).

## Project layout

- `sign_language/landmarks.py` – hand landmark feature extraction (normalized 21-point + handedness).
- `sign_language/ollama_data.py` – Ollama integration (tips, label suggestions, sign ideas).
- `collect_data.py` – record hand landmarks per sign class (shows Ollama tips if available).
- `validate_with_ollama.py` – validate data and get suggestions using Ollama.
- `train_model.py` – train ensemble on collected data with augmentation; save model and scaler.
- `detect_realtime.py` – webcam + MediaPipe + model inference with smoothing.
- `sign_data/` – config, collected `.npy` data, saved model and scaler.

## Tips for accurate results

- Use good lighting and a plain background.
- **1-hand mode:** One hand in frame. **2-hand mode (ISL):** 1 or 2 hands in frame (both work).
- Collect at least 50–80 samples per sign and run `validate_with_ollama.py` for tips.
- Add more signs via `sign_data/config.json`, then collect and re-run `train_model.py`.
- If you have an old `model.pkl` without a scaler, re-run `train_model.py` to generate `scaler.pkl`.
