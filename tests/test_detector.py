from types import SimpleNamespace

import pytest

from models.detector import ObjectDetector


class FakeValue:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeBox:
    def __init__(self, coordinates):
        self.coordinates = coordinates

    def tolist(self):
        return self.coordinates


def test_detect_returns_all_objects(monkeypatch):
    result = SimpleNamespace(boxes=SimpleNamespace(
        xyxy=[FakeBox((10, 10, 50, 50)), FakeBox((100, 10, 140, 50))],
        cls=[FakeValue(56), FakeValue(56)],
        conf=[FakeValue(0.82), FakeValue(0.18)],
    ))

    class FakeModel:
        names = {56: "chair"}

        def predict(self, image, **kwargs):
            assert kwargs["conf"] == 0.10
            return [result]

    monkeypatch.setattr("models.detector.YOLO", lambda model_name: FakeModel())
    detector = ObjectDetector()

    detections = detector.detect(object())

    assert len(detections) == 2
    assert [detection.class_name for detection in detections] == ["chair", "chair"]


def test_detector_rejects_invalid_confidence(monkeypatch):
    def unexpected_model_load(_model_name):
        pytest.fail("No debe cargar el modelo si la configuración es inválida.")

    monkeypatch.setattr("models.detector.YOLO", unexpected_model_load)

    with pytest.raises(ValueError, match="entre 0.0 y 1.0"):
        ObjectDetector(confidence_threshold=1.5)


def test_detect_rejects_invalid_confidence(monkeypatch):
    class FakeModel:
        names = {}

    monkeypatch.setattr("models.detector.YOLO", lambda _model_name: FakeModel())
    detector = ObjectDetector()

    with pytest.raises(ValueError, match="entre 0.0 y 1.0"):
        detector.detect(object(), confidence_threshold=-0.1)


def test_detect_handles_missing_boxes(monkeypatch):
    result = SimpleNamespace(boxes=None)

    class FakeModel:
        names = {}

        def predict(self, image, **kwargs):
            return [result]

    monkeypatch.setattr("models.detector.YOLO", lambda _model_name: FakeModel())
    detector = ObjectDetector()

    assert detector.detect(object()) == []
