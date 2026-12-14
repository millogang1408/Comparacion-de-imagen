import math

from models.detection import Detection


def iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def normalized_center_distance(detection_a: Detection, detection_b: Detection, image_width: int, image_height: int) -> float:
    ax, ay = detection_a.center
    bx, by = detection_b.center
    distance = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2)
    diagonal = math.sqrt(image_width ** 2 + image_height ** 2)
    return distance / diagonal if diagonal > 0 else 1.0


def matching_cost(detection_a: Detection, detection_b: Detection, image_width: int, image_height: int,
                  alpha: float = 0.7, beta: float = 0.3) -> tuple[float, float]:
    distance = normalized_center_distance(detection_a, detection_b, image_width, image_height)
    overlap = iou(detection_a.box, detection_b.box)
    cost = alpha * distance + beta * (1.0 - overlap)
    return cost, distance
