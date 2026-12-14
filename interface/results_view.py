import cv2

from association.matching import Match
from association.classification import ObjectChange


COLORS = {
    "nuevo": (255, 145, 35),
    "desaparecido": (55, 55, 235),
    "desplazado": (35, 175, 255),
    "sin cambios": (55, 175, 75),
}


def draw_detections(image_bgr, detections, change_types: dict[int, str]) -> object:
    canvas = image_bgr.copy()
    for index, detection in enumerate(detections, start=1):
        change_type = change_types.get(index - 1, "sin cambios")
        color = COLORS.get(change_type, (180, 180, 180))
        x1, y1, x2, y2 = (round(value) for value in detection.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{index} {detection.class_name} {detection.confidence:.2f}"
        cv2.rectangle(canvas, (x1, max(0, y1 - 24)), (min(canvas.shape[1], x1 + 260), y1), color, -1)
        cv2.putText(canvas, label, (x1 + 3, max(12, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def draw_results(image_a, image_b, detections_a, detections_b, changes,
                 matches: list[Match]) -> tuple[object, object]:
    type_a: dict[int, str] = {}
    type_b: dict[int, str] = {}

    for change in changes:
        if change.detection_a is not None:
            type_a[detections_a.index(change.detection_a)] = change.change_type
        if change.detection_b is not None:
            type_b[detections_b.index(change.detection_b)] = change.change_type

    canvas_a = draw_detections(image_a, detections_a, type_a)
    canvas_b = draw_detections(image_b, detections_b, type_b)

    for match in matches:
        ax, ay = match.detection_a.center
        bx, by = match.detection_b.center
        cv2.line(canvas_a, (round(ax), round(ay)), (round(bx), round(by)), (220, 220, 220), 1)

    return canvas_a, canvas_b


def draw_legend(image_bgr):
    canvas = image_bgr.copy()
    labels = [("Nuevo", COLORS["nuevo"]), ("Desaparecido", COLORS["desaparecido"]),
              ("Desplazado", COLORS["desplazado"]), ("Sin cambios", COLORS["sin cambios"])]
    y = 25
    for label, color in labels:
        cv2.rectangle(canvas, (10, y - 14), (30, y + 2), color, -1)
        cv2.putText(canvas, label, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return canvas
