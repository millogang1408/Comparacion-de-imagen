from dataclasses import dataclass

from scipy.optimize import linear_sum_assignment

from models.detection import Detection
from association.cost_function import matching_cost


@dataclass(frozen=True)
class Match:
    detection_a: Detection
    detection_b: Detection
    cost: float
    normalized_distance: float


def associate(detections_a: list[Detection], detections_b: list[Detection], image_width: int,
              image_height: int, max_cost: float = 0.55, alpha: float = 0.7,
              beta: float = 0.3) -> tuple[list[Match], list[Detection], list[Detection]]:
    unmatched_a = set(range(len(detections_a)))
    unmatched_b = set(range(len(detections_b)))
    matches: list[Match] = []

    class_ids = sorted({item.class_id for item in detections_a} | {item.class_id for item in detections_b})

    for class_id in class_ids:
        group_a = [(index, item) for index, item in enumerate(detections_a) if item.class_id == class_id]
        group_b = [(index, item) for index, item in enumerate(detections_b) if item.class_id == class_id]
        if not group_a or not group_b:
            continue

        cost_matrix = [[0.0] * len(group_b) for _ in group_a]
        distance_matrix = [[0.0] * len(group_b) for _ in group_a]

        for row, (_, item_a) in enumerate(group_a):
            for column, (_, item_b) in enumerate(group_b):
                cost, distance = matching_cost(item_a, item_b, image_width, image_height, alpha, beta)
                cost_matrix[row][column] = cost
                distance_matrix[row][column] = distance

        rows, columns = linear_sum_assignment(cost_matrix)
        for row, column in zip(rows, columns):
            cost = cost_matrix[row][column]
            if cost > max_cost:
                continue

            index_a, item_a = group_a[row]
            index_b, item_b = group_b[column]
            matches.append(Match(item_a, item_b, cost, distance_matrix[row][column]))
            unmatched_a.discard(index_a)
            unmatched_b.discard(index_b)

    disappeared = [item for index, item in enumerate(detections_a) if index in unmatched_a]
    new = [item for index, item in enumerate(detections_b) if index in unmatched_b]
    return matches, disappeared, new
