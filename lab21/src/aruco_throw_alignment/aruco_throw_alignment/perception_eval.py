"""Compare ArUco position estimators on a recorded dataset (from perception_capture). No ROS.

Every method runs on the same frames, so the differences are the methods, not the scene:

  corner refinement   none (the node today) | subpix | apriltag
  estimator           pnp      IPPE square, lower-reprojection solution (the node today)
                      pnp_up   IPPE square, the solution whose face points up (tags on the floor)
                      floor    ray through the tag centre meets the floor plane z = floor_z
                      depth    ray through the tag centre, scaled by the aligned depth inside the tag

Baseline = none + pnp. Reported per method:
  spread     robust scatter of each tag's detections about that tag's median, horizontal (cm);
             repeatability across frames and viewpoints, also split by camera range
  z spread   std of the tags' median heights (cm); tags all on the floor should agree (n/a for floor)
  pair err   with --truth: |estimated - tape| horizontal distance between tag pairs (cm), and the
             mean ratio estimated/tape (1.00 = no scale error)
With --truth, a marker-size check also reports, per refinement, the size that best fits the tape
for pnp (a mis-set size_m scales every pnp distance by about the same factor).

    ros2 run aruco_throw_alignment perception_eval perception_runs/RUN --truth truth.yaml
    python3 -m aruco_throw_alignment.perception_eval RUN [RUN ...] [--floor-z -0.998]

Writes RUN/report/ (or --out): summary.csv, per_tag.csv, detections.csv, and plots if
matplotlib is installed.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml


REFINEMENTS = ("none", "subpix", "apriltag")
ESTIMATORS = ("pnp", "pnp_up", "floor", "depth")
RANGE_BINS = (0.0, 1.2, 1.6, 2.0, math.inf)


# ---------------------------------------------------------------- geometry

def quaternion_matrix(q):
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def diagonal_center(corners):
    """Image of the square's centre: where the diagonals cross (the corner mean is biased under
    perspective)."""
    p0, p1, p2, p3 = (np.append(c, 1.0) for c in corners)
    point = np.cross(np.cross(p0, p2), np.cross(p1, p3))
    if abs(point[2]) < 1e-12:
        return np.mean(corners, axis=0)
    return point[:2] / point[2]


def robust_std(values, axis=0):
    values = np.asarray(values, dtype=float)
    median = np.median(values, axis=axis)
    return 1.4826 * np.median(np.abs(values - median), axis=axis)


# ---------------------------------------------------------------- detection

def make_detector(dictionary_name, refinement):
    aruco = cv2.aruco
    dictionary_id = getattr(aruco, dictionary_name)
    dictionary = (aruco.getPredefinedDictionary(dictionary_id)
                  if hasattr(aruco, "getPredefinedDictionary")
                  else aruco.Dictionary_get(dictionary_id))
    params = (aruco.DetectorParameters() if hasattr(aruco, "DetectorParameters")
              else aruco.DetectorParameters_create())
    params.cornerRefinementMethod = getattr(aruco, f"CORNER_REFINE_{refinement.upper()}")
    if refinement == "subpix":
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary, params)
        return lambda image: detector.detectMarkers(image)[:2]
    return lambda image: aruco.detectMarkers(image, dictionary, parameters=params)[:2]


class Frame:
    def __init__(self, run, entry):
        self.run = run
        self.name = f"{run.name}/{entry['frame']}"
        self.path = run / entry["frame"]
        self.depth_path = run / entry["depth"] if entry.get("depth") else None
        transform = entry["T_base_camera"]
        self.rotation = quaternion_matrix(transform["quaternion_xyzw"])
        self.translation = np.asarray(transform["translation"], dtype=float)
        self.stop = entry.get("stop")

    def image(self):
        return cv2.imread(str(self.path), cv2.IMREAD_GRAYSCALE)

    def depth(self):
        if self.depth_path is None or not self.depth_path.is_file():
            return None
        return cv2.imread(str(self.depth_path), cv2.IMREAD_UNCHANGED)


def load_runs(paths):
    """[(session, [Frame])] for each run folder."""
    runs = []
    for path in paths:
        run = Path(path)
        session = json.loads((run / "session.json").read_text())
        with open(run / "frames.jsonl", encoding="utf-8") as stream:
            frames = [Frame(run, json.loads(line)) for line in stream if line.strip()]
        runs.append((session, frames))
    return runs


# ---------------------------------------------------------------- estimators

def _object_points(size):
    h = size / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


def pnp_candidates(corners, size, K, D):
    """[(reprojection_px, position_camera, rotation_camera)] for both IPPE solutions."""
    obj = _object_points(size)
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    out = []
    if not ok:
        return out
    for rvec, tvec in zip(rvecs, tvecs):
        t = np.asarray(tvec, dtype=float).reshape(3)
        if t[2] <= 0:
            continue
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        error = float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - corners) ** 2, axis=1))))
        out.append((error, t, cv2.Rodrigues(rvec)[0]))
    return out


def center_ray(corners, K, D):
    """Unit ray (camera frame) through the tag centre, from undistorted corners."""
    undistorted = cv2.undistortPoints(corners.reshape(-1, 1, 2), K, D, P=K).reshape(4, 2)
    u, v = diagonal_center(undistorted)
    ray = np.linalg.solve(K, np.array([u, v, 1.0]))
    return ray / ray[2], undistorted


def detect_all(frames, session, refinement, max_reprojection):
    """Per detection: frame, tag, corners, PnP candidates, centre ray. Estimator-independent."""
    info = session["camera_info"]
    K = np.asarray(info["K"], dtype=float).reshape(3, 3)
    D = np.asarray(info["D"], dtype=float)
    sizes = {int(t["id"]): float(t["size_m"]) for t in session["markers"]["targets"]}
    detect = make_detector(session["markers"]["dictionary"], refinement)
    rows = []
    for frame in frames:
        image = frame.image()
        if image is None:
            continue
        corners, ids = detect(image)
        if ids is None:
            continue
        depth = None
        for c, marker_id in zip(corners, np.asarray(ids).reshape(-1)):
            marker_id = int(marker_id)
            if marker_id not in sizes:
                continue
            c = np.asarray(c, dtype=np.float64).reshape(4, 2)
            candidates = pnp_candidates(c, sizes[marker_id], K, D)
            if not candidates or min(x[0] for x in candidates) > max_reprojection:
                continue
            ray, undistorted = center_ray(c, K, D)
            if frame.depth_path is not None and depth is None:
                depth = frame.depth()
            rows.append({"frame": frame, "tag": marker_id, "corners": c,
                         "undistorted": undistorted, "candidates": candidates, "ray": ray,
                         "depth": depth, "units": float(session.get("depth_units_m", 0.001)),
                         "side_px": float(np.mean(np.linalg.norm(np.roll(c, 1, 0) - c, axis=1)))})
    return rows


def estimate(row, estimator, floor_z=None, size_scale=1.0):
    """Tag centre in base_link (3,) or None."""
    frame = row["frame"]
    R, t = frame.rotation, frame.translation
    if estimator in ("pnp", "pnp_up"):
        if estimator == "pnp":
            _, position, _ = min(row["candidates"], key=lambda c: c[0])
        else:  # face normal (marker +z) closest to base +z
            _, position, _ = max(row["candidates"], key=lambda c: (R @ c[2][:, 2])[2])
        return t + R @ (position * size_scale)
    if estimator == "floor":
        direction = R @ row["ray"]
        if floor_z is None or direction[2] >= -1e-6:
            return None
        s = (floor_z - t[2]) / direction[2]
        return t + s * direction if s > 0 else None
    if estimator == "depth":
        depth = row["depth"]
        if depth is None:
            return None
        mask = np.zeros(depth.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(row["corners"]).astype(np.int32), 1)
        values = depth[(mask > 0) & (depth > 0)]
        if values.size < 5:
            return None
        z = float(np.median(values)) * row["units"]
        return t + R @ (row["ray"] * z)
    raise ValueError(estimator)


def auto_floor_z(rows):
    """(floor height, source) when none is given: the median depth-camera height of the tags if
    depth was recorded, else the nearest quarter of the pnp detections. The pnp fallback inherits
    any pnp scale error (a wrong size_m), so a tape-measured floor_z_m is better."""
    depth = [p[2] for p in (estimate(r, "depth") for r in rows) if p is not None]
    if len(depth) >= 5:
        return float(np.median(depth)), "auto from depth"
    points = sorted((np.linalg.norm(p - r["frame"].translation), p[2])
                    for r in rows for p in [estimate(r, "pnp")])
    if not points:
        return None, "none"
    near = points[: max(3, len(points) // 4)]
    return float(np.median([z for _, z in near])), "auto from nearest pnp (inherits pnp scale)"


# ---------------------------------------------------------------- metrics

def summarize(estimates, truth_pairs):
    """estimates: [(tag, position, camera_range)]. Metrics dict and per-tag rows."""
    by_tag = {}
    for tag, position, distance in estimates:
        by_tag.setdefault(tag, []).append((position, distance))
    per_tag, deviations = [], []
    medians = {}
    for tag, items in sorted(by_tag.items()):
        positions = np.array([p for p, _ in items])
        median = np.median(positions, axis=0)
        medians[tag] = median
        horizontal = np.linalg.norm(positions[:, :2] - median[:2], axis=1)
        deviations += [(d, r) for d, (_, r) in zip(horizontal, items)]
        sigma = robust_std(positions)
        per_tag.append({"tag": tag, "n": len(items), "x": median[0], "y": median[1],
                        "z": median[2], "sx_cm": 100 * sigma[0], "sy_cm": 100 * sigma[1],
                        "sz_cm": 100 * sigma[2],
                        "spread_cm": 100 * 1.4826 * float(np.median(horizontal)),
                        "range_m": float(np.median([r for _, r in items]))})
    result = {"detections": len(estimates), "tags": len(by_tag)}
    if deviations:
        d = np.array(deviations)
        result["spread_cm"] = 100 * 1.4826 * float(np.median(d[:, 0]))
        for low, high in zip(RANGE_BINS[:-1], RANGE_BINS[1:]):
            chosen = d[(d[:, 1] >= low) & (d[:, 1] < high), 0]
            result[f"spread_{low:g}-{high:g}m_cm"] = (
                100 * 1.4826 * float(np.median(chosen)) if chosen.size >= 3 else None)
    if len(medians) >= 2:
        result["z_spread_cm"] = 100 * float(np.std([m[2] for m in medians.values()]))
    errors, ratios, pair_rows = [], [], []
    for a, b, tape in truth_pairs:
        if a in medians and b in medians:
            est = float(np.linalg.norm(medians[a][:2] - medians[b][:2]))
            errors.append(est - tape)
            ratios.append(est / tape)
            pair_rows.append((a, b, tape, est))
    if errors:
        result["pair_mae_cm"] = 100 * float(np.mean(np.abs(errors)))
        result["pair_ratio"] = float(np.mean(ratios))
        result["pairs"] = pair_rows
    return result, per_tag


def best_size_scale(rows, truth_pairs):
    """Scale on size_m that best fits the tape distances for pnp, or None."""
    if not truth_pairs:
        return None
    best = None
    for s in np.arange(0.80, 1.2501, 0.0025):
        est = [(r["tag"], estimate(r, "pnp", size_scale=s), 0.0) for r in rows]
        result, _ = summarize(est, truth_pairs)
        if "pair_mae_cm" in result and (best is None or result["pair_mae_cm"] < best[1]):
            best = (float(s), result["pair_mae_cm"])
    return best


# ---------------------------------------------------------------- report

def _fmt(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def run(paths, truth_path=None, floor_z=None, out=None, max_reprojection=2.0, tags=None):
    truth = yaml.safe_load(Path(truth_path).read_text()) if truth_path else {}
    truth_pairs = [(int(a), int(b), float(d)) for a, b, d in (truth or {}).get("pairs", [])]
    if floor_z is None and truth and truth.get("floor_z_m") is not None:
        floor_z = float(truth["floor_z_m"])
    runs = load_runs(paths)
    out = Path(out) if out else Path(paths[0]) / "report"
    out.mkdir(parents=True, exist_ok=True)
    has_depth = any(f.depth_path is not None for _, frames in runs for f in frames)
    total_frames = sum(len(frames) for _, frames in runs)
    print(f"{total_frames} frames from {len(runs)} run(s); depth frames: "
          f"{'yes' if has_depth else 'no (depth estimator skipped)'}")

    summary, per_tag_rows, detection_rows, scatter = [], [], [], {}
    floor_used, size_fit = {}, {}
    for refinement in REFINEMENTS:
        rows = []
        for session, frames in runs:
            rows += detect_all(frames, session, refinement, max_reprojection)
        if tags:
            rows = [r for r in rows if r["tag"] in tags]
        z_floor, source = (floor_z, "given") if floor_z is not None else auto_floor_z(rows)
        floor_used[refinement] = (z_floor, source)
        for estimator in ESTIMATORS:
            if estimator == "depth" and not has_depth:
                continue
            name = f"{refinement}+{estimator}"
            estimates = []
            for r in rows:
                p = estimate(r, estimator, floor_z=z_floor)
                if p is None:
                    continue
                camera_range = float(np.linalg.norm(p - r["frame"].translation))
                estimates.append((r["tag"], p, camera_range))
                detection_rows.append({"method": name, "frame": r["frame"].name, "tag": r["tag"],
                                       "x": p[0], "y": p[1], "z": p[2],
                                       "camera_range_m": camera_range, "side_px": r["side_px"],
                                       "reprojection_px": min(c[0] for c in r["candidates"])})
            result, per_tag = summarize(estimates, truth_pairs)
            result["method"] = name
            if estimator == "floor":
                result["z_spread_cm"] = None
                result["floor_z"] = z_floor
            summary.append(result)
            per_tag_rows += [{"method": name, **row} for row in per_tag]
            scatter[name] = estimates
        size_fit[refinement] = best_size_scale(rows, truth_pairs)

    # ---- print
    bins = [f"spread_{lo:g}-{hi:g}m_cm" for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:])]
    bin_labels = [f"<{RANGE_BINS[1]:g}"] + [f"{lo:g}-{hi:g}" for lo, hi in
                                           zip(RANGE_BINS[1:-2], RANGE_BINS[2:-1])] + [f">{RANGE_BINS[-2]:g}"]
    key = (lambda r: r.get("pair_mae_cm", math.inf)) if truth_pairs else \
        (lambda r: r.get("spread_cm", math.inf))
    print("\nMethod (refinement+estimator), best first by "
          + ("tape pair error" if truth_pairs else "spread (no --truth)") + "; baseline = none+pnp")
    header = (f"{'method':18s} {'det':>5s} {'tags':>4s} {'spread':>7s} "
              + " ".join(f"{b:>8s}" for b in bin_labels) + f" {'z sprd':>7s}")
    if truth_pairs:
        header += f" {'pair err':>8s} {'ratio':>6s}"
    print(header + "\n" + " " * 34 + "cm, by camera range (m)")
    for r in sorted(summary, key=key):
        line = (f"{r['method']:18s} {r['detections']:5d} {r['tags']:4d} "
                f"{_fmt(r.get('spread_cm')):>7s} "
                + " ".join(f"{_fmt(r.get(b)):>8s}" for b in bins)
                + f" {_fmt(r.get('z_spread_cm')):>7s}")
        if truth_pairs:
            line += f" {_fmt(r.get('pair_mae_cm')):>8s} {_fmt(r.get('pair_ratio'), 3):>6s}"
        print(line + ("   <- baseline" if r["method"] == "none+pnp" else ""))
    print("\nFloor height used by the floor estimator: " + ", ".join(
        f"{k} {_fmt(v, 3)} m ({src})" for k, (v, src) in floor_used.items()))
    if truth_pairs:
        base = next((r for r in summary if r["method"] == "none+pnp"), None)
        if base and base.get("pairs"):
            print("\nBaseline pairs (tape vs estimated, horizontal):")
            for a, b, tape, est in base["pairs"]:
                print(f"  {a}-{b}: tape {tape * 100:.1f} cm  estimated {est * 100:.1f} cm  "
                      f"({(est - tape) * 100:+.1f})")
        if any(size_fit.values()):
            sizes = {float(t["size_m"]) for s, _ in runs for t in s["markers"]["targets"]}
            size = sizes.pop() if len(sizes) == 1 else None
            print("\nMarker-size check (pnp): the size_m scale that best fits the tape, per corner "
                  "refinement.\n  Unrefined corners can bias the apparent size too, so trust the "
                  "refinement with the lowest pnp pair error, then measure the black square.")
            for refinement, fit in size_fit.items():
                if fit:
                    print(f"  {refinement:8s} size_m x {fit[0]:.3f}"
                          + (f" = {size * fit[0] * 100:.2f} cm" if size else "")
                          + f"  (pair error at that size {fit[1]:.1f} cm)")

    # ---- files
    def write_csv(name, rows):
        if not rows:
            return
        fields = list(dict.fromkeys(k for row in rows for k in row if k != "pairs"))
        with open(out / name, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    write_csv("summary.csv", summary)
    write_csv("per_tag.csv", per_tag_rows)
    write_csv("detections.csv", detection_rows)
    _plots(out, scatter, summary)
    print(f"\nWrote {out}/summary.csv, per_tag.csv, detections.csv")
    return summary


def _plots(out, scatter, summary):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plots")
        return
    names = list(scatter)
    cols = 4 if len(names) > 9 else 3
    rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), squeeze=False)
    tags = sorted({t for est in scatter.values() for t, _, _ in est})
    colors = {t: plt.cm.tab10(i % 10) for i, t in enumerate(tags)}
    for ax, name in zip(axes.flat, names):
        for tag in tags:
            pts = np.array([p for t, p, _ in scatter[name] if t == tag])
            if pts.size:
                ax.scatter(pts[:, 1], pts[:, 0], s=6, color=colors[tag], alpha=0.6)
                m = np.median(pts, axis=0)
                ax.annotate(str(tag), (m[1], m[0]), fontsize=8, ha="center")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("y (m)")
        ax.set_ylabel("x (m)")
        ax.invert_xaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.suptitle("Tag positions in base_link, every detection (top-down)")
    fig.tight_layout()
    fig.savefig(out / "top_down.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in names:
        est = scatter[name]
        if not est:
            continue
        by_tag = {}
        for t, p, r in est:
            by_tag.setdefault(t, []).append((p, r))
        dev = []
        for items in by_tag.values():
            med = np.median([p for p, _ in items], axis=0)
            dev += [(r, np.linalg.norm(p[:2] - med[:2])) for p, r in items]
        dev = np.array(dev)
        edges = np.arange(0.6, 2.61, 0.2)
        centres, values = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            chosen = dev[(dev[:, 0] >= lo) & (dev[:, 0] < hi), 1]
            if chosen.size >= 3:
                centres.append((lo + hi) / 2)
                values.append(100 * 1.4826 * np.median(chosen))
        style = "-" if name.endswith("pnp") else "--" if "floor" in name else ":"
        ax.plot(centres, values, style, marker="o", ms=3, label=name,
                lw=2.5 if name == "none+pnp" else 1.2)
    ax.set_xlabel("camera to tag (m)")
    ax.set_ylabel("horizontal spread (cm)")
    ax.set_title("Repeatability vs range")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "spread_vs_range.png", dpi=120)
    plt.close(fig)
    print(f"Plots: {out}/top_down.png, {out}/spread_vs_range.png")


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="Run folder(s) from perception_capture")
    parser.add_argument("--truth", help="YAML with tape-measured tag pairs (and floor_z_m)")
    parser.add_argument("--floor-z", type=float, default=None,
                        help="Floor height in base_link for the floor estimator (default: auto)")
    parser.add_argument("--out", help="Report folder (default FIRST_RUN/report)")
    parser.add_argument("--max-reprojection", type=float, default=2.0,
                        help="Drop detections above this reprojection error, px (default 2.0)")
    parser.add_argument("--tags", type=int, nargs="*", help="Only these tag IDs")
    parsed = parser.parse_args(args)
    run(parsed.runs, parsed.truth, parsed.floor_z, parsed.out, parsed.max_reprojection,
        set(parsed.tags) if parsed.tags else None)


if __name__ == "__main__":
    main()
