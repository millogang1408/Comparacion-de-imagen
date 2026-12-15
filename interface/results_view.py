import cv2

from association.matching import Match


COLORS = {
    "nuevo": (255, 145, 35),
    "desaparecido": (55, 55, 235),
    "desplazado": (35, 175, 255),
    "sin cambios": (55, 175, 75),
}


def draw_detections(image_bgr, detections, change_types: dict[int, str],
                    pair_ids: dict[int, int]) -> object:
    canvas = image_bgr.copy()
    for index, detection in enumerate(detections):
        change_type = change_types.get(index, "sin cambios")
        color = COLORS.get(change_type, (180, 180, 180))
        x1, y1, x2, y2 = (round(value) for value in detection.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        pair_label = f" #{pair_ids[index]}" if index in pair_ids else ""
        family_label = f"[{detection.family}] " if detection.family else ""
        label = f"{family_label}{detection.class_name}{pair_label} {detection.confidence:.2f}"
        label_y = max(16, y1 - 7)
        cv2.putText(canvas, label, (x1 + 3, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, color, 3, cv2.LINE_AA)
        cv2.putText(canvas, label, (x1 + 3, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def draw_results(image_a, image_b, detections_a, detections_b, changes,
                 matches: list[Match]) -> tuple[object, object]:
    index_a = {id(detection): index for index, detection in enumerate(detections_a)}
    index_b = {id(detection): index for index, detection in enumerate(detections_b)}
    type_a: dict[int, str] = {}
    type_b: dict[int, str] = {}
    pair_a: dict[int, int] = {}
    pair_b: dict[int, int] = {}

    for change in changes:
        if change.detection_a is not None:
            type_a[index_a[id(change.detection_a)]] = change.change_type
        if change.detection_b is not None:
            type_b[index_b[id(change.detection_b)]] = change.change_type

    # El mismo identificador permite localizar la pareja en ambas fotografías.
    for pair_number, match in enumerate(matches, start=1):
        pair_a[index_a[id(match.detection_a)]] = pair_number
        pair_b[index_b[id(match.detection_b)]] = pair_number

    canvas_a = draw_detections(image_a, detections_a, type_a, pair_a)
    canvas_b = draw_detections(image_b, detections_b, type_b, pair_b)
    return canvas_a, canvas_b


def draw_legend(image_bgr):
    canvas = image_bgr.copy()
    labels = [("Nuevo", COLORS["nuevo"]), ("Desaparecido", COLORS["desaparecido"]),
              ("Desplazado", COLORS["desplazado"]), ("Sin cambios", COLORS["sin cambios"])]
    y = 25
    for label, color in labels:
        cv2.rectangle(canvas, (10, y - 14), (30, y + 2), color, -1)
        cv2.putText(canvas, label, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return canvas
