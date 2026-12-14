import numpy as np


def mean_absolute_difference(original: np.ndarray, processed: np.ndarray) -> float:
    original_gray = np.mean(original, axis=2)
    processed_gray = np.mean(processed, axis=2)
    return float(np.mean(np.abs(original_gray - processed_gray)))


def resize_for_comparison(image: np.ndarray, width: int = 640) -> np.ndarray:
    import cv2

    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
