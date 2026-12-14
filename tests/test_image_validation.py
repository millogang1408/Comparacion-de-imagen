import numpy as np
import pytest

from processing.image_validation import validate_image_pair


def test_pair_with_equal_dimensions_is_accepted():
    image_a = np.zeros((80, 120, 3), dtype=np.uint8)
    image_b = np.ones((80, 120, 3), dtype=np.uint8)
    assert validate_image_pair(image_a, image_b) == (120, 80)


@pytest.mark.parametrize("shape_b", [(80, 121, 3), (81, 120, 3)])
def test_pair_with_different_dimensions_is_rejected(shape_b):
    image_a = np.zeros((80, 120, 3), dtype=np.uint8)
    image_b = np.zeros(shape_b, dtype=np.uint8)
    with pytest.raises(ValueError, match="mismas dimensiones"):
        validate_image_pair(image_a, image_b)


def test_non_three_channel_image_is_rejected():
    image_a = np.zeros((80, 120, 3), dtype=np.uint8)
    image_b = np.zeros((80, 120), dtype=np.uint8)
    with pytest.raises(ValueError):
        validate_image_pair(image_a, image_b)
