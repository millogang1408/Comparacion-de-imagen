import numpy as np

from processing.image_comparison import mean_absolute_difference
from processing.preprocessing import clahe_lab, normalize_luminance, preprocess


def test_preprocessing_preserves_shape():
    image = np.random.default_rng(7).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    for mode in ("none", "clahe", "luminance", "clahe_luminance"):
        result = preprocess(image, mode)
        assert result.shape == image.shape


def test_preprocessing_unknown_mode_is_rejected():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    try:
        preprocess(image, "invalid")
    except ValueError:
        return
    raise AssertionError("Se esperaba ValueError")


def test_comparison_returns_non_negative_difference():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    value = mean_absolute_difference(image, clahe_lab(image))
    assert value >= 0.0


def test_normalization_changes_overly_dark_image():
    dark = np.full((64, 64, 3), 20, dtype=np.uint8)
    result = normalize_luminance(dark)
    difference = mean_absolute_difference(dark, result)
    assert difference > 0.0
