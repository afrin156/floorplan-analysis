from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def preprocess(data: bytes) -> np.ndarray:
    """Decode, convert to grayscale and boost faint lines."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    if image is None:
        raise ValueError("Not a valid image")
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX) if image.std() > 0 else image
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


@lru_cache(maxsize=1)
def load_model():
    if not Path("model.pt").exists():
        raise FileNotFoundError("model.pt not found. Run: python train.py")
    from ultralytics import YOLO
    return YOLO("model.pt")


def detect(data: bytes, confidence: float = 0.4):
    image = preprocess(data)
    result = load_model().predict(image, conf=confidence, verbose=False)[0]
    detections = [{"element": result.names[int(b.cls)], "confidence": round(float(b.conf), 3),
                   "box": [int(v) for v in b.xyxy[0].tolist()]} for b in result.boxes]
    return image, detections


def annotate(image, detections):
    output = image.copy()
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(output, f"{d['element']} {d['confidence']:.2f}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return output
