import random

import cv2
import pytest
from fastapi.testclient import TestClient

import detector
from api import app
from generate_data import make_plan

client = TestClient(app)


def png():
    return cv2.imencode(".png", make_plan(random.Random(1))[0])[1].tobytes()


def test_generator_boxes_are_valid():
    for seed in range(50):
        _, boxes = make_plan(random.Random(seed))
        assert len(boxes) == 8
        assert all(0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 640 for _, x1, y1, x2, y2 in boxes)


def test_preprocess():
    assert detector.preprocess(png()).shape == (640, 640, 3)
    with pytest.raises(ValueError):
        detector.preprocess(b"not an image")


def test_analyze(monkeypatch):
    found = [{"element": "door", "confidence": 0.9, "box": [1, 2, 3, 4]}]
    monkeypatch.setattr(detector, "detect", lambda data, conf: (None, found))
    body = client.post("/analyze", files={"file": ("a.png", png())}).json()
    assert body["counts"] == {"door": 1}
