"""Open-vocabulary object detector for people, animals, plants and objects.

YOLO-World uses text prompts to detect classes without retraining. The prompt
vocabulary is deliberately explicit and can be extended as the project evolves.
"""
from ultralytics import YOLOWorld

from models.detection import Detection
from models.detector import _validate_confidence


MODEL_NAME = "yolov8s-worldv2.pt"

PROMPTS_BY_FAMILY = {
    "persona": ["person", "child", "adult person"],
    "animal": [
        "dog", "cat", "bird", "horse", "cow", "sheep", "goat", "chicken",
        "duck", "rabbit", "pig", "deer", "squirrel", "monkey", "turtle",
        "lizard", "snake", "fish", "butterfly", "bee",
    ],
    "planta": [
        "tree", "palm tree", "bush", "shrub", "plant", "potted plant",
        "flower", "grass", "vine", "cactus", "crop plant",
    ],
    "objeto": [
        "car", "bicycle", "motorcycle", "bus", "truck", "boat", "airplane",
        "bench", "chair", "table", "sofa", "bed", "cabinet", "door",
        "window", "fence", "wall", "building", "house", "streetlight",
        "traffic sign", "trash can", "backpack", "suitcase", "bottle",
        "cup", "book", "laptop", "computer monitor", "television",
        "refrigerator", "microwave", "umbrella", "handbag", "suitcase",
        "wheelbarrow", "toolbox", "bicycle helmet", "box", "plant pot",
    ],
}

PROMPTS = [prompt for family_prompts in PROMPTS_BY_FAMILY.values()
           for prompt in family_prompts]
FAMILY_BY_PROMPT = {
    prompt: family
    for family, family_prompts in PROMPTS_BY_FAMILY.items()
    for prompt in family_prompts
}


class OpenVocabularyDetector:
    """Detect configured text categories and return the shared Detection type."""

    def __init__(self, model_name: str = MODEL_NAME, confidence_threshold: float = 0.10):
        self.model_name = model_name
        self.confidence_threshold = _validate_confidence(confidence_threshold)
        self.model = YOLOWorld(model_name)
        self.model.set_classes(PROMPTS)

    def detect(self, image_bgr, confidence_threshold: float | None = None) -> list[Detection]:
        threshold = (self.confidence_threshold if confidence_threshold is None
                    else _validate_confidence(confidence_threshold))
        result = self.model.predict(image_bgr, conf=threshold, verbose=False)[0]
        if result.boxes is None:
            return []

        detections = []
        names = self.model.names
        for box, class_id, confidence in zip(
            result.boxes.xyxy, result.boxes.cls, result.boxes.conf
        ):
            index = int(class_id.item())
            name = names[index] if not isinstance(names, dict) else names[index]
            name = str(name)
            coordinates = tuple(float(value) for value in box.tolist())
            detections.append(Detection(
                class_id=index,
                class_name=name,
                confidence=float(confidence.item()),
                box=coordinates,
                family=FAMILY_BY_PROMPT.get(name, "objeto"),
            ))
        return detections
