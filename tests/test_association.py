from association.classification import classify_changes, summarize_changes
from association.matching import associate
from models.detection import Detection


def detection(class_id: int, name: str, box: tuple[float, float, float, float], confidence: float = 0.9) -> Detection:
    return Detection(class_id, name, confidence, box)


def test_no_changes():
    a = [detection(56, "chair", (10, 10, 50, 50))]
    b = [detection(56, "chair", (12, 11, 52, 51))]
    matches, disappeared, new = associate(a, b, 640, 480)
    changes = classify_changes(matches, disappeared, new)
    assert summarize_changes(changes)["sin cambios"] == 1
    assert summarize_changes(changes)["desplazado"] == 0


def test_new_disappeared_and_moved():
    a = [detection(56, "chair", (10, 10, 50, 50)), detection(60, "dining table", (100, 100, 180, 150))]
    b = [detection(56, "chair", (220, 210, 260, 250)), detection(39, "bottle", (300, 300, 330, 380))]
    matches, disappeared, new = associate(a, b, 640, 480, max_cost=0.80)
    changes = classify_changes(matches, disappeared, new, movement_threshold=0.035)
    summary = summarize_changes(changes)
    assert summary == {"nuevo": 1, "desaparecido": 1, "desplazado": 1, "sin cambios": 0}


def test_multiple_same_category_has_no_duplicate_assignment():
    a = [detection(56, "chair", (10, 10, 50, 50)), detection(56, "chair", (100, 10, 140, 50))]
    b = [detection(56, "chair", (12, 12, 52, 52)), detection(56, "chair", (102, 12, 142, 52))]
    matches, disappeared, new = associate(a, b, 640, 480)
    assert len(matches) == 2
    assert not disappeared
    assert not new



def test_rejects_out_of_threshold_pair_without_blocking_valid_pair():
    a = [
        detection(56, "chair", (10, 10, 50, 50)),
        detection(56, "chair", (100, 10, 140, 50)),
    ]
    b = [
        detection(56, "chair", (12, 10, 52, 50)),
        detection(56, "chair", (500, 10, 540, 50)),
    ]
    matches, disappeared, new = associate(a, b, 640, 480, max_cost=0.20)

    assert len(matches) == 1
    assert matches[0].detection_a == a[0]
    assert matches[0].detection_b == b[0]
    assert disappeared == [a[1]]
    assert new == [b[1]]


def test_empty_detection_sides_are_reported_as_unmatched():
    a = [detection(56, "chair", (10, 10, 50, 50))]
    matches, disappeared, new = associate(a, [], 640, 480)
    assert matches == []
    assert disappeared == a
    assert new == []


def test_invalid_image_dimensions_are_rejected():
    try:
        associate([], [], 0, 480)
    except ValueError:
        return
    raise AssertionError("Se esperaba ValueError para dimensiones no positivas")
