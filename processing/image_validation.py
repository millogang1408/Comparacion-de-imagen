from pathlib import Path

import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    import cv2

    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"No existe el archivo: {image_path}")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"No se pudo leer la imagen: {image_path}")
    if image.shape[0] < 32 or image.shape[1] < 32:
        raise ValueError("Las dimensiones de la imagen deben ser al menos 32 x 32 píxeles.")
    return image


def validate_image_pair(image_a: np.ndarray, image_b: np.ndarray) -> tuple[int, int]:
    if image_a is None or image_b is None:
        raise ValueError("Se requieren dos imágenes.")
    if image_a.ndim != 3 or image_b.ndim != 3:
        raise ValueError("Las imágenes deben tener tres canales BGR.")
    if image_a.shape[2] != 3 or image_b.shape[2] != 3:
        raise ValueError("Las imágenes deben tener exactamente tres canales BGR.")

    height_a, width_a = image_a.shape[:2]
    height_b, width_b = image_b.shape[:2]
    if (width_a, height_a) != (width_b, height_b):
        raise ValueError(
            "Las imágenes deben tener exactamente las mismas dimensiones para comparar "
            "coordenadas de objetos sin introducir un error de escala."
        )

    return width_a, height_a
