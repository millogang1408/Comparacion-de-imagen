from dataclasses import dataclass

from association.matching import Match


@dataclass(frozen=True)
class ObjectChange:
    category: str
    change_type: str
    detection_a: object = None
    detection_b: object = None
    normalized_distance: float = 0.0


def classify_changes(matches: list[Match], disappeared: list, new: list,
                     movement_threshold: float = 0.035) -> list[ObjectChange]:
    changes: list[ObjectChange] = []

    for match in matches:
        change_type = "desplazado" if match.normalized_distance >= movement_threshold else "sin cambios"
        changes.append(ObjectChange(
            category=match.detection_a.class_name,
            change_type=change_type,
            detection_a=match.detection_a,
            detection_b=match.detection_b,
            normalized_distance=match.normalized_distance,
        ))

    for detection in disappeared:
        changes.append(ObjectChange(
            category=detection.class_name,
            change_type="desaparecido",
            detection_a=detection,
        ))

    for detection in new:
        changes.append(ObjectChange(
            category=detection.class_name,
            change_type="nuevo",
            detection_b=detection,
        ))

    return changes


def summarize_changes(changes: list[ObjectChange]) -> dict:
    summary = {
        "nuevo": 0,
        "desaparecido": 0,
        "desplazado": 0,
        "sin cambios": 0,
    }
    for change in changes:
        summary[change.change_type] += 1
    return summary
