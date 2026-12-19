import cv2
import numpy as np
import pytest

from aruco_throw_alignment.detector import ArucoPoseDetector


def marker_image(dictionary, marker_id, size):
    # generateImageMarker is OpenCV 4.7+; the system OpenCV 4.5 used by ROS calls it drawMarker.
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    return cv2.aruco.drawMarker(dictionary, marker_id, size)


def test_ippe_square_estimates_centered_marker_position():
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV ArUco module is unavailable")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    marker = marker_image(dictionary, 7, 200)
    image = np.full((480, 640), 255, dtype=np.uint8)
    image[140:340, 220:420] = marker

    detector = ArucoPoseDetector({7: 0.05}, "DICT_5X5_250")
    detector.set_camera_info(
        [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
        np.zeros(5),
    )
    detection = detector.detect(image)[7]

    assert detection is not None
    assert detection.center_px == pytest.approx([319.5, 239.5], abs=0.5)
    assert detection.horizontal_error_rad == pytest.approx(0.0, abs=0.002)
    assert detection.position_camera[0] == pytest.approx(0.0, abs=0.002)
    assert detection.position_camera[1] == pytest.approx(0.0, abs=0.002)
    assert detection.position_camera[2] == pytest.approx(0.15, abs=0.01)
    assert detection.reprojection_error_px < 0.1


def test_detector_uses_size_configured_for_each_marker_id():
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV ArUco module is unavailable")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    image = np.full((450, 850), 255, dtype=np.uint8)
    image[150:300, 100:250] = marker_image(dictionary, 5, 150)
    image[150:300, 600:750] = marker_image(dictionary, 7, 150)

    detector = ArucoPoseDetector({5: 0.05, 7: 0.10}, "DICT_5X5_250")
    detector.set_camera_info(
        [[600.0, 0.0, 425.0], [0.0, 600.0, 225.0], [0.0, 0.0, 1.0]],
        np.zeros(5),
    )
    detections = detector.detect(image)

    assert set(detections) == {5, 7}
    assert detections[7].position_camera[2] == pytest.approx(
        2.0 * detections[5].position_camera[2], rel=0.02
    )
