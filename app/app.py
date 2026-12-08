"""Food-101 classifier REST service (Flask).

GET  /accuracy -> values of metrics.json (written by kaggle/train.py)
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
import threading
from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError
from torchvision import models
from torchvision import transforms as T

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent / "model"))
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
_ck = torch.load(MODEL_DIR / "model.pt", map_location="cpu")
CLASSES = _ck["classes"]
MODEL = models.resnet50(weights=None)
MODEL.fc = nn.Linear(MODEL.fc.in_features, len(CLASSES))
MODEL.load_state_dict(_ck["state_dict"])
MODEL.eval()
del _ck

# Same preprocessing as the test-set evaluation in kaggle/train.py
PREPROCESS = T.Compose([
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
_lock = threading.Lock()

app = Flask(__name__)


@app.get("/")
def index():
    return jsonify({"service": "food101-classifier", "student_id": METRICS.get("student_id"),
                    "endpoints": ["GET /accuracy", "POST /predict (multipart field 'image')"]})


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/accuracy")
def accuracy():
    return jsonify({k: METRICS.get(k) for k in FIELDS})


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "send the picture as multipart field 'image'"}), 400
    try:
        img = Image.open(io.BytesIO(f.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "could not read the image"}), 400
    x = PREPROCESS(img).unsqueeze(0)
    with _lock, torch.inference_mode():
        p = torch.softmax(MODEL(x), dim=1)[0]
    conf, idx = p.max(0)
    return jsonify({"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
