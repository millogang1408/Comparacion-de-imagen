"""Detección experimental de cambios en escenas exteriores."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class ChangedRegion:
    box: tuple[int, int, int, int]
    area_pixels: int
    area_ratio: float


@dataclass(frozen=True)
class OutdoorChangeResult:
    aligned_b: np.ndarray
    difference: np.ndarray
    mask: np.ndarray
    regions: tuple[ChangedRegion, ...]
    homography: np.ndarray


def _validate_pair(image_a: np.ndarray, image_b: np.ndarray) -> None:
    for image in (image_a, image_b):
        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("Se requieren dos imágenes válidas.")
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Las imágenes deben ser BGR de 8 bits y tres canales.")
        if min(image.shape[:2]) < 64:
            raise ValueError("Las imágenes deben medir al menos 64 x 64 píxeles.")


def _normalize_luminance(image_a: np.ndarray, image_b: np.ndarray):
    lab_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2LAB)
    lab_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2LAB)
    la = lab_a[:, :, 0].astype(np.float32)
    lb = lab_b[:, :, 0].astype(np.float32)
    mean_a, std_a = float(la.mean()), max(float(la.std()), 1.0)
    mean_b, std_b = float(lb.mean()), max(float(lb.std()), 1.0)
    lab_b[:, :, 0] = np.clip((lb - mean_b) * (std_a / std_b) + mean_a, 0, 255).astype(np.uint8)
    return lab_a, lab_b


def compare_aligned_scenes(image_a, image_b_aligned, min_area_ratio=0.001, blur_size=5):
    """Compara imágenes ya alineadas y devuelve mapa, máscara y regiones."""
    _validate_pair(image_a, image_b_aligned)
    if image_a.shape != image_b_aligned.shape:
        raise ValueError("Las imágenes alineadas deben tener las mismas dimensiones.")
    if not 0.0 <= min_area_ratio < 1.0:
        raise ValueError("min_area_ratio debe estar en [0, 1).")
    if blur_size < 1 or blur_size % 2 == 0:
        raise ValueError("blur_size debe ser un entero positivo impar.")

    lab_a, lab_b = _normalize_luminance(image_a, image_b_aligned)
    delta_l = cv2.absdiff(lab_a[:, :, 0], lab_b[:, :, 0])
    delta_a = cv2.absdiff(lab_a[:, :, 1], lab_b[:, :, 1])
    delta_b = cv2.absdiff(lab_a[:, :, 2], lab_b[:, :, 2])
    chroma = cv2.addWeighted(delta_a, 0.5, delta_b, 0.5, 0)
    difference = cv2.addWeighted(delta_l, 0.55, chroma, 0.45, 0)
    difference = cv2.GaussianBlur(difference, (blur_size, blur_size), 0)

    _, mask = cv2.threshold(difference, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    height, width = mask.shape
    minimum_area = max(16, int(height * width * min_area_ratio))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for index in range(1, count):
        x, y, region_width, region_height, area = (int(value) for value in stats[index])
        if area >= minimum_area:
            regions.append(ChangedRegion(
                box=(x, y, x + region_width, y + region_height),
                area_pixels=area,
                area_ratio=area / float(width * height),
            ))
    return difference, mask, tuple(regions)


def register_and_compare(image_a, image_b, min_matches=12, min_inlier_ratio=0.25,
                         min_area_ratio=0.001):
    """Alinea B sobre A con ORB/RANSAC y detecta regiones diferentes."""
    _validate_pair(image_a, image_b)
    if min_matches < 4:
        raise ValueError("min_matches debe ser al menos 4.")
    if not 0.0 <= min_inlier_ratio <= 1.0:
        raise ValueError("min_inlier_ratio debe estar en [0, 1].")

    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=5000, scaleFactor=1.2, nlevels=8)
    key_a, desc_a = orb.detectAndCompute(gray_a, None)
    key_b, desc_b = orb.detectAndCompute(gray_b, None)
    if desc_a is None or desc_b is None:
        raise ValueError("No hay suficientes detalles visuales para alinear las imágenes.")

    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_b, desc_a, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(good) < min_matches:
        raise ValueError(f"Alineación insuficiente: solo {len(good)} correspondencias válidas.")

    points_b = np.float32([key_b[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
    points_a = np.float32([key_a[item.trainIdx].pt for item in good]).reshape(-1, 1, 2)
    homography, inliers = cv2.findHomography(points_b, points_a, cv2.RANSAC, 4.0)
    if homography is None or inliers is None:
        raise ValueError("No se pudo estimar una transformación geométrica fiable.")
    inlier_ratio = float(inliers.ravel().mean())
    if inlier_ratio < min_inlier_ratio:
        raise ValueError(f"Alineación poco fiable: proporción de inliers {inlier_ratio:.2f}.")

    height, width = image_a.shape[:2]
    aligned_b = cv2.warpPerspective(image_b, homography, (width, height))
    valid = cv2.warpPerspective(
        np.full(image_b.shape[:2], 255, dtype=np.uint8), homography, (width, height)
    )
    difference, mask, regions = compare_aligned_scenes(
        image_a, aligned_b, min_area_ratio=min_area_ratio
    )
    mask[valid == 0] = 0
    difference[valid == 0] = 0
    return OutdoorChangeResult(aligned_b, difference, mask, regions, homography)
