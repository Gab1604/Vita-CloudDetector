import numpy as np
import pytest

from vita_cloud_detector import (
    DetectorConfig,
    class_statistics,
    scene_decision,
    strict_valid_mask,
)
from vita_cloud_detector.postprocessing import postprocess


def test_detector_config_rejects_invalid_decision_thresholds() -> None:
    with pytest.raises(ValueError):
        DetectorConfig(
            process_max_unusable_percentage=60.0,
            reject_min_unusable_percentage=30.0,
        )


def test_strict_valid_mask_requires_all_three_bands() -> None:
    image = np.ones((3, 2, 2), dtype=np.float32)
    image[1, 0, 1] = 0.0

    valid = strict_valid_mask(image)

    assert valid.tolist() == [[True, False], [True, True]]


def test_class_statistics() -> None:
    mask = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    valid = np.ones((2, 2), dtype=bool)

    result = class_statistics(mask, valid)

    assert result["valid_pixels"] == 4
    assert result["class_counts"]["clear"] == 1
    assert result["cloud_only_fraction"] == pytest.approx(0.5)
    assert result["unusable_fraction"] == pytest.approx(0.75)


def test_postprocessing_matches_official_operational_policy() -> None:
    semantic = np.zeros((10, 10), dtype=np.uint8)
    semantic[3:7, 3:7] = 1
    semantic[0, 0] = 1
    invalid = np.zeros((10, 10), dtype=bool)
    invalid[9, 9] = True

    result = postprocess(
        semantic,
        classes={
            "clear": 0,
            "thick_cloud": 1,
            "thin_cloud": 2,
            "cloud_shadow": 3,
        },
        config={
            "include_shadow_as_unusable": True,
            "dilation_pixels": 2,
            "minimum_region_pixels": 16,
        },
        invalid=invalid,
    )

    assert result[0, 0] == 0
    assert result[3:7, 3:7].all()
    assert result[1, 3] == 1
    assert result[9, 9] == 1


def test_three_state_decision_policy() -> None:
    config = DetectorConfig(
        process_max_unusable_percentage=30.0,
        reject_min_unusable_percentage=60.0,
    )

    assert scene_decision(30.0, config) == "PROCESS"
    assert scene_decision(30.01, config) == "PROCESS_CLEAR_AREAS"
    assert scene_decision(59.99, config) == "PROCESS_CLEAR_AREAS"
    assert scene_decision(60.0, config) == "REJECT"
