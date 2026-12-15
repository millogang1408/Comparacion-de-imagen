import cv2
import numpy as np
import pytest

from processing.outdoor_change_detection import compare_aligned_scenes, register_and_compare


def test_aligned_scene_finds_large_added_region():
    before = np.full((160, 200, 3), 110, dtype=np.uint8)
    after = before.copy()
    cv2.rectangle(after, (70, 45), (135, 120), (20, 40, 220), -1)
    difference, mask, regions = compare_aligned_scenes(before, after, min_area_ratio=0.005)
    assert difference.shape == before.shape[:2]
    assert mask.shape == before.shape[:2]
    assert len(regions) >= 1
    assert any(region.area_pixels > 1000 for region in regions)


def test_aligned_scene_rejects_different_dimensions():
    a = np.zeros((100, 100, 3), dtype=np.uint8)
    b = np.zeros((100, 120, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="mismas dimensiones"):
        compare_aligned_scenes(a, b)


def test_registration_rejects_textureless_images():
    a = np.zeros((128, 128, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="detalles visuales"):
        register_and_compare(a, a.copy())


def test_invalid_minimum_area_is_rejected():
    a = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="min_area_ratio"):
        compare_aligned_scenes(a, a, min_area_ratio=1.0)
