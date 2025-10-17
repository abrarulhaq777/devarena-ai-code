import torch
from ultralytics import YOLO
import numpy as np
import os
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best.pt")
CONF_THRESHOLD = 0.5

def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = YOLO(MODEL_PATH)
    model.to(device)
    return model

def predict(model, frame: np.ndarray):
    # frame should be BGR
    results = model(frame, device=model.device, verbose=False, imgsz=640, conf=CONF_THRESHOLD)[0]
    detections = []
    for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
        x1, y1, x2, y2 = map(int, box)
        detections.append({
            "bbox": [x1, y1, x2, y2],
            "label": model.names[int(cls)],
            "confidence": float(conf)
        })
    return {"detections": detections}
