from types import SimpleNamespace

import pytest

from models.open_vocabulary_detector import (
    FAMILY_BY_PROMPT,
    PROMPTS,
    OpenVocabularyDetector,
)


class Value:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class Box:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


def test_prompt_vocabulary_covers_four_families():
    assert set(FAMILY_BY_PROMPT.values()) == {"persona", "animal", "planta", "objeto"}
    assert len(PROMPTS) == len(set(PROMPTS))


def test_open_vocabulary_detector_returns_family(monkeypatch):
    result = SimpleNamespace(boxes=SimpleNamespace(
        xyxy=[Box((1, 2, 30, 40)), Box((50, 5, 90, 60))],
        cls=[Value(0), Value(1)],
        conf=[Value(0.91), Value(0.76)],
    ))

    class FakeModel:
        names = {0: "person", 1: "tree"}

        def set_classes(self, classes):
            assert classes == PROMPTS

        def predict(self, image, **kwargs):
            assert kwargs["conf"] == 0.1
            return [result]

    monkeypatch.setattr(
        "models.open_vocabulary_detector.YOLOWorld",
        lambda _name: FakeModel(),
    )
    detector = OpenVocabularyDetector()
    detections = detector.detect(object())

    assert [item.family for item in detections] == ["persona", "planta"]
    assert [item.class_name for item in detections] == ["person", "tree"]


def test_open_vocabulary_detector_handles_no_boxes(monkeypatch):
    class FakeModel:
        names = {}

        def set_classes(self, _classes):
            pass

        def predict(self, _image, **_kwargs):
            return [SimpleNamespace(boxes=None)]

    monkeypatch.setattr(
        "models.open_vocabulary_detector.YOLOWorld",
        lambda _name: FakeModel(),
    )
    assert OpenVocabularyDetector().detect(object()) == []


def test_invalid_confidence_is_rejected_before_model_load(monkeypatch):
    def fail(_name):
        pytest.fail("No se debe cargar el modelo.")

    monkeypatch.setattr("models.open_vocabulary_detector.YOLOWorld", fail)
    with pytest.raises(ValueError):
        OpenVocabularyDetector(confidence_threshold=2.0)
