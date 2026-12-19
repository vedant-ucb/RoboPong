import math

import numpy as np


def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def wrapped_distance(first, second):
    return abs(wrap_to_pi(first - second))


def nearest_equivalent(angle, reference, minimum, maximum):
    candidates = [
        angle + turns * 2.0 * math.pi
        for turns in range(-3, 4)
        if minimum <= angle + turns * 2.0 * math.pi <= maximum
    ]
    if not candidates:
        raise ValueError(
            f"No equivalent of {angle:.6f} rad lies in [{minimum:.6f}, {maximum:.6f}]"
        )
    return min(candidates, key=lambda candidate: abs(candidate - reference))


def normalize_quaternion(quaternion):
    quaternion = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm(quaternion)
    if norm == 0.0:
        raise ValueError("Quaternion cannot be zero")
    return quaternion / norm


def quaternion_multiply(first, second):
    x1, y1, z1, w1 = normalize_quaternion(first)
    x2, y2, z2, w2 = normalize_quaternion(second)
    return normalize_quaternion(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def quaternion_angular_distance(first, second):
    first = normalize_quaternion(first)
    second = normalize_quaternion(second)
    # q and -q represent the same rotation.
    dot = float(np.clip(abs(np.dot(first, second)), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def quaternion_matrix(quaternion):
    x, y, z, w = normalize_quaternion(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_quaternion(matrix):
    matrix = np.asarray(matrix, dtype=float)
    trace = np.trace(matrix)
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = [
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
            0.25 * scale,
        ]
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quaternion = [
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
            ]
        elif index == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quaternion = [
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
            ]
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quaternion = [
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
    return normalize_quaternion(quaternion)


def compose_pose(first_position, first_quaternion, second_position, second_quaternion):
    first_position = np.asarray(first_position, dtype=float)
    second_position = np.asarray(second_position, dtype=float)
    position = first_position + quaternion_matrix(first_quaternion) @ second_position
    quaternion = quaternion_multiply(first_quaternion, second_quaternion)
    return position, quaternion


def mean_quaternion(quaternions):
    reference = normalize_quaternion(quaternions[0])
    aligned = []
    for quaternion in quaternions:
        quaternion = normalize_quaternion(quaternion)
        aligned.append(-quaternion if np.dot(reference, quaternion) < 0.0 else quaternion)
    return normalize_quaternion(np.mean(aligned, axis=0))


def robust_pose_estimate(positions, quaternions, outlier_radius, minimum_inliers):
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if len(positions) != len(quaternions):
        raise ValueError("positions and quaternions must have equal length")

    median = np.median(positions, axis=0)
    distances = np.linalg.norm(positions - median, axis=1)
    inliers = distances <= outlier_radius
    if int(np.count_nonzero(inliers)) < minimum_inliers:
        raise ValueError(
            f"Only {np.count_nonzero(inliers)} pose samples survived outlier rejection; "
            f"need {minimum_inliers}"
        )

    accepted_positions = positions[inliers]
    position = np.mean(accepted_positions, axis=0)
    covariance = np.cov(accepted_positions, rowvar=False, ddof=1)
    accepted_quaternions = [q for q, keep in zip(quaternions, inliers) if keep]
    quaternion = mean_quaternion(accepted_quaternions)
    return position, quaternion, covariance, inliers
