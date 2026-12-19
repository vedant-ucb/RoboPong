"""Perception error survey: floor heatmaps, bias model and where to place tags next. No ROS.

Input: the folder characterize_capture appends to (samples.csv, footprints.json). For every
placement with a touched ground truth it computes the error of the deployed multi-view
estimate (and of each single view, for comparison), split into

  radial      along the line from the robot base to the tag (+ = estimate too far out),
  tangential  across it (+ = estimate counterclockwise, toward +y, seen from above),
  height      z,

plus repeatability (scatter of the repeats at one placement). It then

  * interpolates each over the floor the camera sweeps (thin-plate RBF through the placement
    means) and draws heatmaps, greyed out where no placement is within --trust m,
  * fits a bias model per component, c0 + c1 * (range - 1.2 m) + c2 * bearing, and checks it
    by leaving whole rounds out: it is only worth applying if the held-out error drops,
  * suggests where to put the tags next: the points of the swept floor farthest from any
    placement so far.

    ros2 run aruco_throw_alignment characterize_eval perception_survey
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

R0 = 1.2  # reference range for the bias model (m)


def load(folder):
    folder = Path(folder)
    rows = list(csv.DictReader(open(folder / "samples.csv")))
    footprints = json.loads((folder / "footprints.json").read_text()) if (folder / "footprints.json").exists() else {}
    polygons = [np.array(p) for polys in footprints.values() for p in polys]
    return rows, polygons


def fit_extra_tag(images_and_wrists, size, K, D, M, T_base_board, tag_id):
    """Where a test tag taped on the board sits, from the truth views: (x, y, theta) in the board
    plane minimising its corners' reprojection over every frame that sees it.
    images_and_wrists: [(grey image, T_base_wrist)]. Returns ((x, y, theta), rms px, frames) or None."""
    import cv2
    from scipy.optimize import least_squares
    from aruco_throw_alignment.calibration_eval import inv_T, make_T
    from aruco_throw_alignment.perception_eval import make_detector
    # AprilTag refinement needs a clean white border and can miss a tag on a busy background
    # (tag 7 among the pegboard holes: 0/87 frames); subpix corners are the fallback.
    detectors = (make_detector("DICT_5X5_250", "apriltag"), make_detector("DICT_5X5_250", "subpix"))
    h = size / 2.0
    local = np.array([[-h, h], [h, h], [h, -h], [-h, -h]])
    seen = []
    for image, T_bw in images_and_wrists:
        for detect in detectors:
            corners, ids = detect(image)
            hit = [c for c, i in zip(corners, np.asarray(ids).reshape(-1)) if int(i) == tag_id] if ids is not None else []
            if hit:
                seen.append((np.asarray(hit[0], float).reshape(4, 2), inv_T(T_base_board) @ T_bw @ M))
                break
    if len(seen) < 3:
        return None
    # Start: the tag's single-frame pose, expressed in the board frame.
    obj = np.c_[local, np.zeros(4)]
    ok, rvec, tvec = cv2.solvePnP(obj, seen[0][0], K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    T_board_tag = seen[0][1] @ make_T(cv2.Rodrigues(rvec)[0], tvec.reshape(3))
    x0 = [T_board_tag[0, 3], T_board_tag[1, 3], math.atan2(T_board_tag[1, 0], T_board_tag[0, 0])]

    def residuals(x):
        rot = np.array([[math.cos(x[2]), -math.sin(x[2])], [math.sin(x[2]), math.cos(x[2])]])
        pts = np.c_[local @ rot.T + x[:2], np.zeros(4)]
        out = []
        for img, T_board_cam in seen:
            T_cam_board = inv_T(T_board_cam)
            proj = cv2.projectPoints(pts, cv2.Rodrigues(T_cam_board[:3, :3])[0], T_cam_board[:3, 3], K, D)[0]
            out.append((proj.reshape(4, 2) - img).ravel())
        return np.concatenate(out)

    sol = least_squares(residuals, x0, loss="huber", f_scale=1.0)
    rms = float(np.sqrt(np.mean(np.sum(sol.fun.reshape(-1, 2) ** 2, axis=1))))
    return tuple(float(v) for v in sol.x), rms, len(seen)


def board_truths(folder, board_path=None):
    """Ground truth from hex-board placements (placement_NNN/ truth views): one joint fit of all
    placements (shared camera mount, recorded intrinsics, a board pose per placement), then each
    tag's centre in base_link. Returns ({(round, tag): xyz}, fit summary) or (None, None)."""
    import cv2
    from aruco_throw_alignment import calibration_eval as cal
    dirs = sorted(Path(folder).glob("placement_*"))
    if not dirs:
        return None, None
    observations, sessions = [], {}
    for d in dirs:
        run = int(d.name.split("_")[1])
        board, K, D, M0, obs, session = cal.load_run(d, board_path, run)
        observations += obs
        sessions[run] = (d, session)
    result, _, _, M, T_bb, board = cal.analyse(board, K, D, M0, observations, refine_markers=False)
    truths, extras = {}, {}
    for run, T in T_bb.items():
        for tag in board.markers:
            truths[(run, tag)] = (T @ np.r_[board.marker_center(tag), 1.0])[:3]
        d, session = sessions[run]
        survey = session.get("survey") or {}
        if not survey.get("extra_tags"):
            continue
        frames = [(cv2.imread(str(d.parent / o.name), cv2.IMREAD_GRAYSCALE), o.T_base_wrist)
                  for o in observations if o.run == run]
        for tag in survey["extra_tags"]:
            fit = fit_extra_tag(frames, float(survey["extra_size_m"]), K, D, M, T, int(tag))
            if fit is None:
                extras[(run, int(tag))] = "seen in fewer than 3 truth frames"
                continue
            (x, y, theta), rms, n = fit
            truths[(run, int(tag))] = (T @ np.array([x, y, 0.0, 1.0]))[:3]
            extras[(run, int(tag))] = f"on the board at ({x * 1000:+.1f}, {y * 1000:+.1f}) mm, fit {rms:.2f} px over {n} frames"
    return truths, {"fit": result, "extra_tags": extras}


def decompose(err_xy, truth_xy):
    """(radial, tangential) components of horizontal errors at the given truths."""
    u = truth_xy / np.linalg.norm(truth_xy, axis=1, keepdims=True)
    t = np.column_stack([-u[:, 1], u[:, 0]])
    return np.sum(err_xy * u, axis=1), np.sum(err_xy * t, axis=1)


def placements(rows):
    """One record per (round, tag) with truth: mean estimate, repeatability, single views."""
    groups = {}
    for r in rows:
        if not r.get("truth_x"):
            continue
        groups.setdefault((int(r["round"]), int(r["tag"])), []).append(r)
    out = []
    for (rnd, tag), items in sorted(groups.items()):
        truth = np.array([float(items[0][k]) for k in ("truth_x", "truth_y", "truth_z")])
        est = np.array([[float(r[k]) for k in ("est_x", "est_y", "est_z")] for r in items])
        views = [np.array(v) for r in items for v in json.loads(r["view_positions"]) or []]
        ranges = [x for r in items for x in json.loads(r["view_ranges_m"]) or []]
        rep = float(np.sqrt(np.mean(np.sum((est[:, :2] - est[:, :2].mean(0)) ** 2, axis=1)))) if len(est) > 1 else np.nan
        out.append({"round": rnd, "tag": tag, "truth": truth, "estimates": est, "mean": est.mean(0),
                    "views": np.array(views) if views else np.zeros((0, 3)),
                    "camera_range_m": float(np.median(ranges)) if ranges else np.nan,
                    "repeatability_m": rep})
    return out


def errors(places):
    """Arrays of fused errors (every repeat) and single-view errors, with their truths."""
    fused, fused_truth, single, single_truth, rounds = [], [], [], [], []
    for p in places:
        for e in p["estimates"]:
            fused.append(e - p["truth"])
            fused_truth.append(p["truth"])
            rounds.append(p["round"])
        for v in p["views"]:
            single.append(v - p["truth"])
            single_truth.append(p["truth"])
    return (np.array(fused), np.array(fused_truth), np.array(rounds),
            np.array(single).reshape(-1, 3), np.array(single_truth).reshape(-1, 3))


def features(truth):
    r = np.linalg.norm(truth[:, :2], axis=1)
    bearing = np.arctan2(truth[:, 1], truth[:, 0])
    return np.column_stack([np.ones(len(truth)), r - R0, bearing])


def fit_bias(err, truth):
    """Least-squares coefficients (3 x 3: radial, tangential, z) of c0 + c1 (r - R0) + c2 bearing."""
    radial, tangential = decompose(err[:, :2], truth[:, :2])
    X = features(truth)
    return np.column_stack([np.linalg.lstsq(X, y, rcond=None)[0] for y in (radial, tangential, err[:, 2])])


def apply_bias(err, truth, coef):
    """Errors left after subtracting the modelled bias."""
    X = features(truth)
    pred = X @ coef
    u = truth[:, :2] / np.linalg.norm(truth[:, :2], axis=1, keepdims=True)
    t = np.column_stack([-u[:, 1], u[:, 0]])
    xy = err[:, :2] - pred[:, :1] * u - pred[:, 1:2] * t
    return np.column_stack([xy, err[:, 2] - pred[:, 2]])


def cross_validate(err, truth, rounds):
    """Leave-one-round-out horizontal RMS (m), raw vs bias-corrected; None below 3 rounds."""
    ids = sorted(set(rounds.tolist()))
    if len(ids) < 3:
        return None
    raw, corrected = [], []
    for rnd in ids:
        test, train = rounds == rnd, rounds != rnd
        coef = fit_bias(err[train], truth[train])
        raw.append(np.linalg.norm(err[test][:, :2], axis=1))
        corrected.append(np.linalg.norm(apply_bias(err[test], truth[test], coef)[:, :2], axis=1))
    raw, corrected = np.concatenate(raw), np.concatenate(corrected)
    return float(np.sqrt(np.mean(raw ** 2))), float(np.sqrt(np.mean(corrected ** 2)))


def in_footprint(points, polygons):
    if not polygons:
        return np.ones(len(points), bool)
    from matplotlib.path import Path as MplPath
    inside = np.zeros(len(points), bool)
    for poly in polygons:
        inside |= MplPath(poly).contains_points(points)
    return inside


THROW_REGION = (0.9, 1.6, 25.0)  # range min / max (m) and |bearing| max (deg) the survey covers


def suggest(places, polygons, count=3, region=None, throw_region=THROW_REGION):
    """Next tag spots: swept-floor points inside the throwing region (range, bearing) farthest
    from every placement so far (and from each other).
    Returns [(x, y, distance to the nearest earlier placement)]."""
    if region is None:
        pts = np.vstack(polygons) if polygons else np.array([p["truth"][:2] for p in places])
        region = (pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max())
    xs = np.arange(region[0], region[1], 0.02)
    ys = np.arange(region[2], region[3], 0.02)
    grid = np.array([(x, y) for x in xs for y in ys])
    grid = grid[in_footprint(grid, polygons)]
    r_min, r_max, bearing_max = throw_region
    rng, bearing = np.hypot(grid[:, 0], grid[:, 1]), np.degrees(np.arctan2(grid[:, 1], grid[:, 0]))
    grid = grid[(rng >= r_min) & (rng <= r_max) & (np.abs(bearing) <= bearing_max)]
    have = np.array([p["truth"][:2] for p in places]).reshape(-1, 2)
    chosen = []
    for _ in range(count):
        ref = np.vstack([have] + ([np.array(chosen)] if chosen else []))
        if len(ref):
            score = np.min(np.linalg.norm(grid[:, None, :] - ref[None, :, :], axis=2), axis=1)
        else:
            score = -np.linalg.norm(grid - grid.mean(0), axis=1)
        chosen.append(grid[int(np.argmax(score))])
    return [(float(p[0]), float(p[1]),
             float(np.min(np.linalg.norm(have - p, axis=1))) if len(have) else math.inf) for p in chosen]


def heatmaps(out, places, polygons, trust):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.interpolate import RBFInterpolator
    except ImportError:
        print("matplotlib/scipy missing: no heatmaps")
        return
    xy = np.array([p["truth"][:2] for p in places])
    err = np.array([p["mean"] - p["truth"] for p in places])
    radial, tangential = decompose(err[:, :2], xy)
    layers = {
        "horizontal error |e| (cm)": 100 * np.linalg.norm(err[:, :2], axis=1),
        "radial error (cm, + = too far out)": 100 * radial,
        "tangential error (cm, + = toward +y)": 100 * tangential,
        "height error (cm)": 100 * err[:, 2],
        "repeatability (cm RMS)": 100 * np.array([p["repeatability_m"] for p in places]),
    }
    pts = np.vstack(polygons) if polygons else xy
    x0, x1 = min(pts[:, 0].min(), xy[:, 0].min()) - 0.05, max(pts[:, 0].max(), xy[:, 0].max()) + 0.05
    y0, y1 = min(pts[:, 1].min(), xy[:, 1].min()) - 0.05, max(pts[:, 1].max(), xy[:, 1].max()) + 0.05
    gx, gy = np.meshgrid(np.linspace(x0, x1, 160), np.linspace(y0, y1, 160))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    near = np.min(np.linalg.norm(grid[:, None] - xy[None], axis=2), axis=1) <= trust
    mask = (in_footprint(grid, polygons) & near).reshape(gx.shape)
    fig, axes = plt.subplots(1, len(layers), figsize=(4.4 * len(layers), 5.2))
    for ax, (title, values) in zip(axes, layers.items()):
        ok = np.isfinite(values)
        if ok.sum() >= 4:
            z = RBFInterpolator(xy[ok], values[ok], kernel="thin_plate_spline", smoothing=0.5)(grid)
            z = np.where(mask.ravel(), z, np.nan).reshape(gx.shape)
            signed = title.startswith(("radial", "tangential", "height"))
            vmax = np.nanmax(np.abs(values[ok])) if signed else np.nanmax(values[ok])
            im = ax.pcolormesh(gy, gx, z, shading="auto", cmap="RdBu_r" if signed else "viridis",
                               vmin=-vmax if signed else 0, vmax=vmax)
            fig.colorbar(im, ax=ax, shrink=0.8)
        ax.scatter(xy[ok, 1], xy[ok, 0], c="k", s=14)
        for poly in polygons:
            ax.plot(np.r_[poly[:, 1], poly[0, 1]], np.r_[poly[:, 0], poly[0, 0]], color="0.75", lw=0.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("y (m, + = robot's left)")
        ax.set_ylabel("x (m, out from the robot)")
        ax.invert_xaxis()
        ax.set_aspect("equal")
    if "horizontal error |e| (cm)" in layers:
        ax = axes[0]
        ax.quiver(xy[:, 1], xy[:, 0], err[:, 1] * 5, err[:, 0] * 5, angles="xy", scale_units="xy", scale=1,
                  color="w", width=0.004)
    fig.suptitle("Multi-view tag estimate vs touched truth (top view; arrows = error x5)")
    fig.tight_layout()
    fig.savefig(out / "error_heatmaps.png", dpi=120)
    plt.close(fig)
    print(f"Heatmaps: {out / 'error_heatmaps.png'}")


def stats_cm(values):
    v = np.asarray(values) * 100
    return {"median": round(float(np.median(v)), 2), "p90": round(float(np.percentile(v, 90)), 2),
            "max": round(float(np.max(v)), 2)} if v.size else {}


def analyse(rows, polygons):
    places = placements(rows)
    if not places:
        raise SystemExit("No placement with a touched ground truth yet")
    fused, fused_truth, rounds, single, single_truth = errors(places)
    radial, tangential = decompose(fused[:, :2], fused_truth[:, :2])
    summary = {
        "placements": len(places), "rounds": len(set(rounds.tolist())), "estimates": len(fused),
        "multi_view_horizontal_cm": stats_cm(np.linalg.norm(fused[:, :2], axis=1)),
        "single_view_horizontal_cm": stats_cm(np.linalg.norm(single[:, :2], axis=1)) if len(single) else {},
        "bias_cm": {"radial": round(float(radial.mean()) * 100, 2),
                    "tangential": round(float(tangential.mean()) * 100, 2),
                    "height": round(float(fused[:, 2].mean()) * 100, 2)},
        "repeatability_cm_median": (round(float(np.nanmedian(reps)) * 100, 2)
                                    if np.isfinite(reps := np.array([p["repeatability_m"] for p in places])).any()
                                    else None),
    }
    if len(fused) >= 6:
        coef = fit_bias(fused, fused_truth)
        summary["bias_model"] = {
            "terms": "c0 + c1 * (range_m - 1.2) + c2 * bearing_rad, metres",
            "radial": [round(float(c), 5) for c in coef[:, 0]],
            "tangential": [round(float(c), 5) for c in coef[:, 1]],
            "height": [round(float(c), 5) for c in coef[:, 2]],
        }
        cv = cross_validate(fused, fused_truth, rounds)
        if cv:
            summary["bias_model"]["held_out_rms_cm"] = {"raw": round(cv[0] * 100, 2), "corrected": round(cv[1] * 100, 2)}
    return summary, places


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="characterize_capture output folder")
    parser.add_argument("--trust", type=float, default=0.25,
                        help="Grey out the heatmap farther than this from any placement, m")
    parser.add_argument("--next", type=int, default=3, help="How many next tag spots to suggest")
    parser.add_argument("--region", type=float, nargs=3, metavar=("R_MIN", "R_MAX", "BEARING_DEG"),
                        help="Only tags whose truth is in this range (m) and |bearing| (deg) band, "
                             "e.g. 0.9 1.6 25 for the throwing region; report goes to report_region/")
    parser.add_argument("--board", metavar="HEX_BOARD_YAML",
                        help="Board definition for the truth fit (default: the one saved with each placement)")
    parsed = parser.parse_args(args)
    rows, polygons = load(parsed.folder)
    truths, truth_fit = board_truths(parsed.folder, parsed.board)
    if truths is not None:
        fit = truth_fit["fit"]
        cal = fit["calibrated_mount"]
        print(f"Ground truth from {len(fit['board_in_base'])} board placements: board lands within "
              f"{cal['board_spread_horizontal_cm_max']} cm horizontally, {cal['board_spread_vertical_cm_max']} cm "
              f"vertically across its truth views (fit {cal['bundle_adjustment_rms_px']} px)")
        if not cal["converged"]:
            print("  WARNING: the truth fit has not converged (needs < 0.5 cm and < 0.6 px): the errors below are\n"
                  "  only as good as that. More placements, spread further apart, usually fix it.")
        print(f"  camera mount from the fit: translation {cal['translation']} quaternion {cal['quaternion_xyzw']}")
        for (run, tag), text in sorted(truth_fit["extra_tags"].items()):
            print(f"  placement {run} tag {tag}: {text}")
        for r in rows:
            key = (int(r["round"]), int(r["tag"]))
            if key in truths:
                r["truth_x"], r["truth_y"], r["truth_z"] = (f"{v:.5f}" for v in truths[key])
    if parsed.region:
        r_min, r_max, b_max = parsed.region
        def inside(r):
            if not r.get("truth_x"):
                return False
            x, y = float(r["truth_x"]), float(r["truth_y"])
            return r_min <= math.hypot(x, y) <= r_max and abs(math.degrees(math.atan2(y, x))) <= b_max
        kept = [r for r in rows if inside(r)]
        print(f"Region {r_min}-{r_max} m, |bearing| <= {b_max} deg: {len(kept)} of {len(rows)} estimates")
        rows = kept
    summary, places = analyse(rows, polygons)
    if parsed.region:
        summary["region"] = {"range_m": [parsed.region[0], parsed.region[1]], "bearing_max_deg": parsed.region[2]}
    if truth_fit is not None:
        summary["truth_fit"] = {"converged": truth_fit["fit"]["calibrated_mount"]["converged"],
                                "mount": {k: truth_fit["fit"]["calibrated_mount"][k] for k in ("translation", "quaternion_xyzw")}}
    out = Path(parsed.folder) / ("report_region" if parsed.region else "report")
    out.mkdir(exist_ok=True)
    print(f"{summary['placements']} placements over {summary['rounds']} rounds, {summary['estimates']} estimates")
    m, s = summary["multi_view_horizontal_cm"], summary["single_view_horizontal_cm"]
    print(f"  multi-view error (horizontal): median {m['median']} cm, p90 {m['p90']} cm, max {m['max']} cm")
    if s:
        print(f"  single view, for comparison:   median {s['median']} cm, p90 {s['p90']} cm, max {s['max']} cm")
    b = summary["bias_cm"]
    print(f"  mean bias: radial {b['radial']:+.2f} cm (+ = too far out), tangential {b['tangential']:+.2f} cm "
          f"(+ = toward +y), height {b['height']:+.2f} cm")
    rep_cm = summary["repeatability_cm_median"]
    print(f"  repeatability (same placement, repeated): "
          + (f"median {rep_cm} cm" if rep_cm is not None else "n/a (needs 2+ repeats)"))
    model = summary.get("bias_model")
    if model and "held_out_rms_cm" in model:
        h = model["held_out_rms_cm"]
        verdict = "worth applying" if h["corrected"] < 0.85 * h["raw"] else "not worth applying yet"
        print(f"  bias model, rounds held out: {h['raw']} cm raw -> {h['corrected']} cm corrected ({verdict})")
    elif model:
        print("  bias model fitted; needs 3+ rounds with truth to be checked on held-out rounds")
    if len(places) >= 4:
        heatmaps(out, places, polygons, parsed.trust)
    else:
        print("  heatmaps need 4+ placements")
    with open(out / "placements.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["round", "tag", "truth_x", "truth_y", "err_x_cm", "err_y_cm", "err_z_cm",
                         "repeatability_cm", "camera_range_m"])
        for p in places:
            e = (p["mean"] - p["truth"]) * 100
            writer.writerow([p["round"], p["tag"], f"{p['truth'][0]:.4f}", f"{p['truth'][1]:.4f}",
                             f"{e[0]:.2f}", f"{e[1]:.2f}", f"{e[2]:.2f}",
                             f"{p['repeatability_m'] * 100:.2f}", f"{p['camera_range_m']:.3f}"])
    (out / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    if truths is not None:
        x, y, gap = suggest(places, polygons, 1)[0]
        print(f"\nNext placement: board centre at about x {x:.2f} m, y {y:+.2f} m (base_link; "
              f"{math.hypot(x, y):.2f} m out at {math.degrees(math.atan2(y, x)):+.0f} deg), turned a different way")
    else:
        print(f"\nNext round, put the tags at (base_link; x out from the robot, y to its left):")
    for x, y, gap in ([] if truths is not None else suggest(places, polygons, parsed.next)):
        print(f"  x {x:.2f} m, y {y:+.2f} m   ({math.hypot(x, y):.2f} m from the base at "
              f"{math.degrees(math.atan2(y, x)):+.0f} deg; {gap * 100:.0f} cm from the nearest placement so far)")
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
