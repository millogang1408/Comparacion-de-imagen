import cv2
import numpy as np


def clahe_lab(image_bgr: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    luminance, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    luminance = clahe.apply(luminance)
    return cv2.cvtColor(cv2.merge((luminance, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def normalize_luminance(image_bgr: np.ndarray, target_mean: float = 128.0) -> np.ndarray:
    result = image_bgr.astype(np.float32)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    mean = max(float(luminance.mean()), 1.0)
    factor = target_mean / mean
    result_lab = lab.copy().astype(np.float32)
    result_lab[:, :, 0] = np.clip(result_lab[:, :, 0] * factor, 0, 255)
    result_lab = result_lab.astype(np.uint8)
    return cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)


def preprocess(image_bgr: np.ndarray, mode: str = "none") -> np.ndarray:
    if mode == "none":
        return image_bgr.copy()
    if mode == "clahe":
        return clahe_lab(image_bgr)
    if mode == "luminance":
        return normalize_luminance(image_bgr)
    if mode == "clahe_luminance":
        return normalize_luminance(clahe_lab(image_bgr))
    raise ValueError(f"Modo de preprocesamiento desconocido: {mode}")
