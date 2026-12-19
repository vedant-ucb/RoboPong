from dataclasses import dataclass

import cv2
import numpy as np

from aruco_throw_alignment.geometry import (
    matrix_quaternion,
    quaternion_angular_distance,
)


TRANSLATION_CONTINUITY_PX_PER_M = 10.0
ROTATION_CONTINUITY_PX_PER_RAD = 2.0


@dataclass(frozen=True)
class MarkerDetection:
    corners: np.ndarray
    center_px: np.ndarray
    horizontal_error_rad: float
    position_camera: np.ndarray
    quaternion_camera: np.ndarray
    reprojection_error_px: float


class ArucoPoseDetector:
    def __init__(self, marker_sizes, dictionary_name, corner_refinement="none"):
        if not hasattr(cv2.aruco, dictionary_name):
            raise ValueError(f"Unknown ArUco dictionary {dictionary_name}")
        dictionary_id = getattr(cv2.aruco, dictionary_name)
        if hasattr(cv2.aruco, "getPredefinedDictionary"):
            self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        else:
            self.dictionary = cv2.aruco.Dictionary_get(dictionary_id)
        if hasattr(cv2.aruco, "DetectorParameters"):
            parameters = cv2.aruco.DetectorParameters()
        else:
            parameters = cv2.aruco.DetectorParameters_create()
        refinement = f"CORNER_REFINE_{str(corner_refinement).upper()}"
        if not hasattr(cv2.aruco, refinement):
            raise ValueError(f"Unknown corner refinement {corner_refinement}")
        parameters.cornerRefinementMethod = getattr(cv2.aruco, refinement)
        self.aruco_detector = (
            cv2.aruco.ArucoDetector(self.dictionary, parameters)
            if hasattr(cv2.aruco, "ArucoDetector")
            else None
        )
        self.parameters = parameters
        self.marker_sizes = dict(marker_sizes)
        self.camera_matrix = None
        self.distortion = None
        self.previous_positions = {}
        self.previous_quaternions = {}

    def set_camera_info(self, camera_matrix, distortion):
        self.camera_matrix = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
        self.distortion = np.asarray(distortion, dtype=float)

    def _detect_markers(self, image):
        if self.aruco_detector is not None:
            return self.aruco_detector.detectMarkers(image)
        return cv2.aruco.detectMarkers(
            image,
            self.dictionary,
            parameters=self.parameters,
        )

    def detect(self, image):
        if self.camera_matrix is None:
            return {}
        corners, marker_ids, _ = self._detect_markers(image)
        if marker_ids is None:
            return {}

        detections = {}
        for index, marker_id in enumerate(np.asarray(marker_ids).reshape(-1)):
            marker_id = int(marker_id)
            if marker_id not in self.marker_sizes:
                continue
            detection = self._estimate_pose(
                marker_id,
                float(self.marker_sizes[marker_id]),
                np.asarray(corners[index], dtype=np.float64).reshape(4, 2),
            )
            if detection is not None:
                detections[marker_id] = detection
        return detections

    def _estimate_pose(self, marker_id, marker_size, image_points):
        half = marker_size / 2.0
        object_points = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float64,
        )
        result = cv2.solvePnPGeneric(
            object_points,
            image_points,
            self.camera_matrix,
            self.distortion,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not result[0]:
            return None

        candidates = []
        for rvec, tvec in zip(result[1], result[2]):
            position = np.asarray(tvec, dtype=float).reshape(3)
            if position[2] <= 0.0:
                continue
            rotation, _ = cv2.Rodrigues(rvec)
            quaternion = matrix_quaternion(rotation)
            projected, _ = cv2.projectPoints(
                object_points,
                rvec,
                tvec,
                self.camera_matrix,
                self.distortion,
            )
            projected = projected.reshape(4, 2)
            reprojection = float(
                np.sqrt(np.mean(np.sum((projected - image_points) ** 2, axis=1)))
            )
            temporal_penalty = (
                0.0
                if marker_id not in self.previous_positions
                else TRANSLATION_CONTINUITY_PX_PER_M
                * float(np.linalg.norm(position - self.previous_positions[marker_id]))
            )
            orientation_penalty = (
                0.0
                if marker_id not in self.previous_quaternions
                else ROTATION_CONTINUITY_PX_PER_RAD
                * quaternion_angular_distance(
                    quaternion, self.previous_quaternions[marker_id]
                )
            )
            candidates.append(
                (
                    reprojection + temporal_penalty + orientation_penalty,
                    reprojection,
                    position,
                    quaternion,
                )
            )
        if not candidates:
            return None

        _, reprojection, position, quaternion = min(
            candidates, key=lambda candidate: candidate[0]
        )
        center = np.mean(image_points, axis=0)
        fx = self.camera_matrix[0, 0]
        cx = self.camera_matrix[0, 2]
        horizontal_error = float(np.arctan2(center[0] - cx, fx))
        self.previous_positions[marker_id] = position
        self.previous_quaternions[marker_id] = quaternion
        return MarkerDetection(
            corners=image_points,
            center_px=center,
            horizontal_error_rad=horizontal_error,
            position_camera=position,
            quaternion_camera=quaternion,
            reprojection_error_px=reprojection,
        )
