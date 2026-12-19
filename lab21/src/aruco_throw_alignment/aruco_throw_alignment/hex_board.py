"""Hexagonal ArUco calibration board: geometry and joint pose estimation. No ROS imports.

Board frame (from the board spec): origin at the hexagon centre, +X right, +Y toward the top
vertex, +Z out of the printed face; every marker lies in Z = 0. Vertices V0..V5 run
counterclockwise from the bottom vertex V0, so V0 = (0, -R), V3 = (0, +R), R = side length.

Each marker sits on one edge Vk -> Vk+1:
  * its corner B (top-right in the marker's own orientation, the mounting reference) is
    `parallel_m` along the edge from Vk and `inward_offset_m` inward from it;
  * its top edge runs parallel to the hexagon edge and faces it, so the marker lies inside the
    board: A = B + s*u, C = B + s*n, D = A + s*n (u = edge direction, n = inward normal,
    s = black-square side). This is the only orientation with B top-right that keeps the
    marker on the board.
OpenCV returns ArUco corners in the order A, B, C, D (top-left, top-right, bottom-right,
bottom-left), which is the order marker_corners() uses.
"""
from dataclasses import dataclass, field

import numpy as np
import yaml


@dataclass(frozen=True)
class HexBoard:
    side_m: float
    inward_offset_m: float
    marker_size_m: float
    markers: dict  # id -> (edge index k for Vk -> Vk+1, parallel offset to B in m)
    dictionary: str = "DICT_5X5_50"
    corner_refinement: str = "apriltag"
    # Measured placement error per marker: id -> (dx m, dy m, dtheta rad) in the board plane,
    # applied about the marker's centre (calibration_eval estimates these).
    adjust: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def vertices(self):
        """(6, 2) vertex coordinates, V0 at the bottom, counterclockwise."""
        angles = np.radians(-90.0 + 60.0 * np.arange(6))
        return self.side_m * np.column_stack([np.cos(angles), np.sin(angles)])

    def marker_corners(self, marker_id):
        """(4, 3) corners A, B, C, D of one marker's black square in the board frame (m)."""
        key = ("corners", marker_id)
        if key not in self._cache:
            edge, parallel = self.markers[marker_id]
            vertices = self.vertices()
            start, end = vertices[edge], vertices[(edge + 1) % 6]
            u = (end - start) / np.linalg.norm(end - start)
            n = np.array([-u[1], u[0]])  # inward normal for counterclockwise edges
            s = self.marker_size_m
            b = start + parallel * u + self.inward_offset_m * n
            a = b + s * u
            c = b + s * n
            d = a + s * n
            corners = np.array([a, b, c, d])
            if marker_id in self.adjust:
                dx, dy, dtheta = self.adjust[marker_id]
                centre = corners.mean(axis=0)
                rot = np.array([[np.cos(dtheta), -np.sin(dtheta)], [np.sin(dtheta), np.cos(dtheta)]])
                corners = (corners - centre) @ rot.T + centre + [dx, dy]
            self._cache[key] = np.column_stack([corners, np.zeros(4)])
        return self._cache[key]

    def marker_center(self, marker_id):
        return self.marker_corners(marker_id).mean(axis=0)

    def marker_frame(self, marker_id):
        """(R, t): the marker's own frame (x right, y up, z out, as OpenCV's single-marker
        pose uses) expressed in the board frame."""
        a, b, c, d = self.marker_corners(marker_id)
        x = (b - a) / np.linalg.norm(b - a)
        y = (a - d) / np.linalg.norm(a - d)
        return np.column_stack([x, y, np.cross(x, y)]), self.marker_center(marker_id)


def load_board(path):
    """HexBoard from the `board:` section of a calibration YAML file."""
    with open(path, "r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    board = raw["board"]
    markers = {
        int(marker_id): (int(spec["edge"]), float(spec["parallel_m"]))
        for marker_id, spec in board["markers"].items()
    }
    adjust = _adjustments(board)
    return HexBoard(
        side_m=float(board["side_m"]),
        inward_offset_m=float(board["inward_offset_m"]),
        marker_size_m=float(board["marker_size_m"]),
        markers=markers,
        dictionary=str(board.get("dictionary", "DICT_5X5_50")),
        corner_refinement=str(board.get("corner_refinement", "apriltag")),
        adjust=adjust,
    )


def _adjustments(board):
    """Optional `adjust_mm_deg: [dx, dy, dtheta]` per marker (mm, mm, deg) -> metres, radians."""
    out = {}
    for marker_id, spec in board["markers"].items():
        if spec.get("adjust_mm_deg") is not None:
            dx, dy, dtheta = (float(v) for v in spec["adjust_mm_deg"])
            out[int(marker_id)] = (dx / 1000.0, dy / 1000.0, np.radians(dtheta))
    return out


def make_detector(board):
    """detect(gray) -> (corners, ids) with the board's dictionary and corner refinement."""
    import cv2  # geometry-only users (the view planner) run without OpenCV
    aruco = cv2.aruco
    dictionary_id = getattr(aruco, board.dictionary)
    dictionary = (aruco.getPredefinedDictionary(dictionary_id)
                  if hasattr(aruco, "getPredefinedDictionary")
                  else aruco.Dictionary_get(dictionary_id))
    params = (aruco.DetectorParameters() if hasattr(aruco, "DetectorParameters")
              else aruco.DetectorParameters_create())
    params.cornerRefinementMethod = getattr(aruco, f"CORNER_REFINE_{board.corner_refinement.upper()}")
    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary, params)
        return lambda image: detector.detectMarkers(image)[:2]
    return lambda image: aruco.detectMarkers(image, dictionary, parameters=params)[:2]


def board_detections(board, corners, ids):
    """{marker id: (4, 2) image corners} for the board's markers only."""
    found = {}
    if ids is None:
        return found
    for c, marker_id in zip(corners, np.asarray(ids).reshape(-1)):
        marker_id = int(marker_id)
        if marker_id in board.markers:
            found[marker_id] = np.asarray(c, dtype=np.float64).reshape(4, 2)
    return found


def _rms(projected, observed):
    return float(np.sqrt(np.mean(np.sum((projected - observed) ** 2, axis=1))))


def estimate_board_pose(board, detections, K, D, min_markers=2, max_marker_rms_px=3.0):
    """Joint PnP over every detected board corner.

    Returns a dict with R, t (board -> camera), rvec, tvec, rms_px, per-marker RMS and the
    marker ids used, or None with fewer than `min_markers` markers. A marker whose corners
    disagree with the rest by more than `max_marker_rms_px` (a wrong or foreign tag with a
    board ID) is dropped and the pose re-solved once.
    """
    import cv2
    K = np.asarray(K, dtype=float).reshape(3, 3)
    D = np.asarray(D, dtype=float).reshape(-1)
    ids = sorted(detections)
    for _ in range(2):
        if len(ids) < min_markers:
            return None
        obj = np.vstack([board.marker_corners(i) for i in ids])
        img = np.vstack([detections[i] for i in ids])
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
        projected = cv2.projectPoints(obj, rvec, tvec, K, D)[0].reshape(-1, 2)
        per_marker = {i: _rms(projected[4 * k:4 * k + 4], img[4 * k:4 * k + 4]) for k, i in enumerate(ids)}
        worst = max(per_marker, key=per_marker.get)
        if per_marker[worst] <= max_marker_rms_px or len(ids) <= min_markers:
            break
        ids = [i for i in ids if i != worst]
    R = cv2.Rodrigues(rvec)[0]
    t = np.asarray(tvec, dtype=float).reshape(3)
    if t[2] <= 0:
        return None
    return {
        "R": R, "t": t, "rvec": np.asarray(rvec).reshape(3), "tvec": t,
        "rms_px": _rms(projected, img), "per_marker_px": per_marker, "ids": ids,
    }
