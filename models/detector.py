from ultralytics import YOLO

from models.detection import Detection


def _validate_confidence(value: float) -> float:
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("El umbral de confianza debe estar entre 0.0 y 1.0.")
    return threshold


class ObjectDetector:
    def __init__(self, model_name: str = "yolo11n.pt", confidence_threshold: float = 0.10):
        self.model_name = model_name
        self.confidence_threshold = _validate_confidence(confidence_threshold)
        self.model = YOLO(model_name)

    def detect(self, image_bgr, confidence_threshold: float | None = None) -> list[Detection]:
        threshold = self.confidence_threshold if confidence_threshold is None else _validate_confidence(confidence_threshold)
        result = self.model.predict(image_bgr, conf=threshold, verbose=False)[0]
        detections: list[Detection] = []

        if result.boxes is None:
            return detections

        for box, class_id, confidence in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
            class_index = int(class_id.item())
            class_name = self.model.names[class_index]
            x1, y1, x2, y2 = (float(value) for value in box.tolist())
            detections.append(Detection(
                class_id=class_index,
                class_name=class_name,
                confidence=float(confidence.item()),
                box=(x1, y1, x2, y2),
            ))

        return detections
