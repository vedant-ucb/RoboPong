"""Render the whole perception -> RL throw run in the sim, move by move, with its timing.

The moves are the ones the robot would make, built by the same planners:

  lab21 perception   tuck -> search pose -> scan start -> sweep shoulder_pan in 0.15 rad steps
                     -> rough tag bearing -> centre -> estimate -> HANDOFF
                     (MoveIt moves are drawn as straight joint moves at the transit speed: an
                     approximation, RRTConnect paths are not straight and planning adds time)
  lab20 RL throw     route_from_pose (scan pose -> throw start), pick_moves (start -> above the
                     ball -> descend -> grip -> lift -> start), the policy swing in the contact sim,
                     then the return to tuck.

Every move is timed twice: at 100 % slider (the move's planned duration) and as run today
(transit and perception at the 20 % slider the runs leave set, the swing at 100 %), plus one
operator ENTER per lab20 move. Writes a video and a JSON timeline.

    cd src/ur7e_sim
    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.flow_sim --target 1.20 0.05 -0.88 --out flow.mp4
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from rl import aim_target
from rl.robot import DEFAULT_CONFIG, DEFAULT_PICK, DEFAULT_POLICY, _load_policy, _settings, policy_plan
from ur7e_throw.fitted_trajectory import ConfigError

LAB21_CONFIG = Path(__file__).resolve().parents[4] / 'lab21' / 'src' / 'aruco_throw_alignment' / 'config' / 'alignment.yaml'
SLIDER_NOW = 0.20          # transit/perception slider the runs leave set (fitted_ros RESET_SPEED)
CENTRING_STEPS = 4         # assumed: small corrective pan steps while centring
ESTIMATE_S = 2.0           # assumed: 30 pose samples at camera rate plus filtering
GRIP_S = 1.5               # close the jaws on the ball and read the result
PROMPT_S = 3.0             # assumed: an operator reads the step and presses ENTER


def _nearest_equivalent(angle, reference, lo, hi):
    best = None
    for k in range(-3, 4):
        a = angle + 2 * math.pi * k
        if lo <= a <= hi and (best is None or abs(a - reference) < abs(best - reference)):
            best = a
    if best is None:
        raise ConfigError(f'No shoulder_pan in [{lo:.2f}, {hi:.2f}] looks at bearing {angle:.2f}')
    return best


def perception_moves(target, transit):
    """The lab21 run as Move-like rows (search, scan, rough bearing, centring, estimate)."""
    import yaml
    from ur7e_throw.fitted_transit import TUCK, Move, _move
    raw = yaml.safe_load(LAB21_CONFIG.read_text())
    search = np.array(raw['poses']['search'], dtype=float)
    s = raw['search']
    lo, hi, step = float(s['shoulder_pan_min']), float(s['shoulder_pan_max']), float(s['step_rad'])
    start_pan, end_pan = (hi, lo) if s['initial_direction'] == 'cw' else (lo, hi)
    bearing = math.atan2(target[1], target[0])
    tag_pan = _nearest_equivalent(bearing + float(raw['geometry']['bearing_to_joint_offset_rad']),
                                  search[0], lo, hi)
    rows = []

    def add(phase, move, kind, note=''):
        rows.append({'phase': phase, 'move': move, 'kind': kind, 'note': note})

    add('perception', _move('MoveIt: tuck -> search pose', TUCK, search, transit), 'moveit')
    scan0 = search.copy(); scan0[0] = start_pan
    add('perception', _move('MoveIt: search pose -> scan start', search, scan0, transit), 'moveit')
    sign = -1.0 if end_pan < start_pan else 1.0
    pans = list(np.arange(start_pan + sign * step, end_pan, sign * step)) + [end_pan]
    current = scan0
    for pan in pans:
        nxt = current.copy(); nxt[0] = pan
        add('perception', Move(f'Scan step to pan {math.degrees(pan):.0f} deg', tuple(current), tuple(nxt),
                               float(s['move_seconds'])), 'scan')
        current = nxt
    rough = search.copy(); rough[0] = tag_pan
    add('perception', _move('MoveIt: -> rough tag bearing', current, rough, transit), 'moveit')
    q = rough.copy()
    for k in range(CENTRING_STEPS):
        nxt = q.copy(); nxt[0] += 0.01 * (-1) ** k
        add('perception', Move('Centre on the tag', tuple(q), tuple(nxt), float(s['move_seconds']) + 0.3), 'scan',
            'assumed')
        q = nxt
    add('perception', Move('Estimate the tag pose (30 samples)', tuple(q), tuple(q), ESTIMATE_S), 'wait', 'assumed')
    return rows, q, tag_pan


def throw_moves(scan_pose, plan, settings, pick):
    from ur7e_throw.fitted_transit import Move, return_moves, route_from_pose
    from ur7e_throw.pick_route import pick_moves
    start = plan.state(0.0)[0]
    rows = [{'phase': 'route to throw start', 'move': m, 'kind': 'transit', 'note': ''}
            for m in route_from_pose(scan_pose, start, settings)]
    down, up = pick_moves(start, pick, settings)
    rows += [{'phase': 'to the ball', 'move': m, 'kind': 'descend' if m.name.startswith('Descend') else 'transit',
              'note': ''} for m in down]
    rows.append({'phase': 'grip', 'move': Move('Close the jaws on the ball', tuple(pick['pose']), tuple(pick['pose']),
                                               GRIP_S), 'kind': 'grip', 'note': ''})
    rows += [{'phase': 'back to throw start', 'move': m, 'kind': 'descend' if m.name.startswith('Lift') else 'transit',
              'note': ''} for m in up]
    rows.append({'phase': 'throw', 'move': Move('RL policy swing', tuple(start), tuple(plan.state(plan.duration)[0]),
                                                float(plan.duration)), 'kind': 'throw', 'note': ''})
    rows += [{'phase': 'return to tuck', 'move': m, 'kind': 'transit', 'note': ''}
             for m in return_moves(plan.state(plan.duration)[0], settings['transit'])]
    return rows


def checked(name, a, b, settings, speed_rad_s, min_s, pick=None):
    """A straight joint move with the robot's own checks (wall, floor, self, joint limits and, near the
    ball, the pick-zone height rule). Raises ConfigError if it fails, like the transit planner."""
    from ur7e_throw.fitted_trajectory import forward
    from ur7e_throw.fitted_transit import SAMPLES_PER_MOVE, Move, _tightest
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    big = float(np.max(np.abs(b - a)))
    move = Move(name, tuple(a), tuple(b), max(1.5 * big / speed_rad_s, min_s))
    poses = [move.pose(k / (SAMPLES_PER_MOVE - 1)) for k in range(SAMPLES_PER_MOVE)]
    worst = _tightest(poses, settings)
    bad = [f'{k} {v * 100:+.1f} cm' for k, v in worst.items() if v < 0]
    if any(np.any(q < settings['position_min_rad']) or np.any(q > settings['position_max_rad']) for q in poses):
        bad.append('joint limits')
    if pick is not None:
        tcp = settings['tcp_offset_m']
        grasp = forward(pick['pose'], tcp)[0]
        for q in poses:
            ball, _, tool, _ = forward(q, tcp)
            for pt in (ball, tool[:3, 3]):
                if np.linalg.norm(pt[:2] - grasp[:2]) <= pick['zone_radius_m'] and pt[2] - grasp[2] < pick['approach_min_m'] - 1e-3:
                    bad.append('pick zone')
                    break
    if bad:
        raise ConfigError(f'{name}: fails {", ".join(sorted(set(bad)))}')
    return move


def proposed_moves(target, plan, settings, pick, speed_rad_s=0.25, min_s=3.0):
    """Pick first, look only at the throwable sector, then go straight to the throw start.

    tuck -> above the ball -> descend, grip, lift -> look at the sector the policy can throw to
    (one pose: the camera's view covers -8..+12 deg) -> centre, estimate -> search posture turned
    -> throw start -> throw -> back above the ball for the next one.
    Every move is a straight joint move that passes the same checks as the candle route.
    """
    import yaml
    from ur7e_throw.fitted_transit import TUCK, Move
    from ur7e_throw.pick_route import pre_pick_pose
    raw = yaml.safe_load(LAB21_CONFIG.read_text())
    search = np.array(raw['poses']['search'], dtype=float)
    lo, hi = float(raw['search']['shoulder_pan_min']), float(raw['search']['shoulder_pan_max'])
    offset = float(raw['geometry']['bearing_to_joint_offset_rad'])
    from rl import nominal as nom
    centre = 0.5 * (nom.THETA_MIN_RAD + nom.THETA_MAX_RAD)
    look = search.copy(); look[0] = _nearest_equivalent(centre + offset, search[0], lo, hi)
    tag = search.copy(); tag[0] = _nearest_equivalent(math.atan2(target[1], target[0]) + offset, look[0], lo, hi)
    start, end = plan.state(0.0)[0], plan.state(plan.duration)[0]
    above = pre_pick_pose(pick['pose'], pick['approach_height_m'], settings['tcp_offset_m'])
    v, m = speed_rad_s, min_s
    rows = []

    def add(phase, move, kind):
        rows.append({'phase': phase, 'move': move, 'kind': kind, 'note': 'proposed'})

    add('pick first', checked('Tuck -> above the ball (one move)', TUCK, above, settings, v, m, pick), 'transit')
    descend = max(1.5 * float(np.max(np.abs(pick['pose'] - above))) / pick['descend_speed_rad_s'], 1.0)
    add('pick first', Move('Descend onto the ball', tuple(above), tuple(pick['pose']), descend), 'descend')
    add('pick first', Move('Close the jaws on the ball', tuple(pick['pose']), tuple(pick['pose']), GRIP_S), 'grip')
    add('pick first', Move('Lift the ball', tuple(pick['pose']), tuple(above), descend), 'descend')
    add('perception', checked('Above the ball -> look at the throwable sector', above, look, settings, v, m, pick),
        'transit')
    add('perception', Move('Detect the tag (one view, no sweep)', tuple(look), tuple(look), 0.5), 'wait')
    q = look
    if np.max(np.abs(tag - look)) > 1e-3:
        add('perception', checked('Turn to the tag', look, tag, settings, v, 0.5), 'scan')
        q = tag
    for k in range(CENTRING_STEPS):
        nxt = q.copy(); nxt[0] += 0.01 * (-1) ** k
        add('perception', Move('Centre on the tag', tuple(q), tuple(nxt), 0.52), 'scan')
        q = nxt
    add('perception', Move('Estimate the tag pose (30 samples)', tuple(q), tuple(q), ESTIMATE_S), 'wait')
    turned = search.copy()
    add('to throw start', checked('Turn the base in the search posture', q, turned, settings, v, m), 'transit')
    add('to throw start', checked('Search posture -> throw start (one move)', turned, start, settings, v, m), 'transit')
    add('throw', Move('RL policy swing', tuple(start), tuple(end), float(plan.duration)), 'throw')
    add('next ball', checked('Throw end -> above the ball (one move)', end, above, settings, v, m, pick), 'transit')
    return rows


def timeline(rows, slider=SLIDER_NOW, prompt_per='move'):
    """Add timing columns: seconds at 100 %, as run (transit at `slider`), and the operator prompts.

    prompt_per: 'move' = one ENTER per lab20 move (today); 'phase' = one ENTER when a phase starts.
    """
    t100 = tnow = 0.0
    out = []
    previous_phase = None
    for r in rows:
        m, kind = r['move'], r['kind']
        at100 = float(m.seconds)
        now = at100 if kind in ('throw', 'grip', 'wait') else at100 / slider
        if prompt_per == 'move':
            prompt = PROMPT_S if kind in ('transit', 'descend', 'grip', 'throw') else 0.0
        else:
            prompt = PROMPT_S if r['phase'] != previous_phase else 0.0
        previous_phase = r['phase']
        out.append({**{k: v for k, v in r.items() if k != 'move'}, 'name': m.name,
                    'start_q': list(m.start), 'end_q': list(m.end),
                    'seconds_100': at100, 'seconds_now': now, 'prompt_s': prompt,
                    'clock_100': t100, 'clock_now': tnow})
        t100 += at100
        tnow += now + prompt
    return out


def render(rows, swing, info, pick, settings, out_path, speedup, fps, size):
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw
    from hande_model import OPEN_TARGET_M
    from play_fitted import grip_command
    from play_pick import grasp_world
    from rl import nominal as nom
    from rl.watch import load_scene, place_bin, play_swing

    model, data, ids = load_scene()
    width, height = size
    model.vis.global_.offwidth, model.vis.global_.offheight = max(width, 640), max(height, 480)
    renderer = mujoco.Renderer(model, height, width)
    # See-through walls (rendering only) and a view over the pick table toward the throw.
    model.geom_rgba[model.geom('front_wall').id][3] = 0.08
    model.geom_rgba[model.geom('rear_wall').id][3] = 0.35
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.65, 0.15, 1.0); cam.distance, cam.azimuth, cam.elevation = 3.6, -122, -30
    grip, jaw_speed = grip_command(nom._STATE['template'])
    place_bin(model, data, info['cup']['xy_m'], info['cup'].get('z_m', 0.0))
    ball_spot = grasp_world(model, data, ids, pick['pose'])
    adr = ids['ball_q']
    writer = imageio.get_writer(out_path, fps=fps, codec='libx264', quality=7, macro_block_size=8)
    holding = False
    total100 = sum(r['seconds_100'] for r in rows)
    totalnow = sum(r['seconds_now'] + r['prompt_s'] for r in rows)
    colors = {'perception': (120, 200, 255), 'throw': (255, 140, 90)}

    def frame(row, index, fraction, extra=''):
        renderer.update_scene(data, cam)
        img = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, width, 70), fill=(15, 15, 20))
        clock100 = row['clock_100'] + fraction * row['seconds_100']
        clocknow = row['clock_now'] + fraction * row['seconds_now']
        color = colors.get('perception' if row['phase'] == 'perception' else 'throw')
        d.text((10, 6), f"[{index + 1}/{len(rows)}] {row['phase']}: {row['name']}{extra}", fill=color)
        d.text((10, 26), f"this move {row['seconds_100']:.1f} s at 100%  |  {row['seconds_now']:.1f} s as run now"
                         + (f" + {row['prompt_s']:.0f} s ENTER" if row['prompt_s'] else ''), fill=(220, 220, 220))
        d.text((10, 46), f"elapsed {clock100:6.1f} / {total100:.0f} s at 100%    {clocknow:6.1f} / {totalnow:.0f} s as run "
                         f"now    (video {speedup:g}x)", fill=(170, 170, 170))
        writer.append_data(np.asarray(img))

    def pose(q, jaws=None):
        data.qpos[ids['arm_q']] = q
        if jaws is not None:
            for side in ('left', 'right'):
                data.qpos[ids['jaws'][side][0]] = jaws
        mujoco.mj_kinematics(model, data)
        data.qpos[adr:adr + 3] = data.site_xpos[ids['grasp_site']] if holding else ball_spot
        data.qpos[adr + 3:adr + 7] = (1, 0, 0, 0)
        mujoco.mj_forward(model, data)

    from ur7e_throw.fitted_transit import Move
    jaws = OPEN_TARGET_M
    for i, row in enumerate(rows):
        move = Move(row['name'], tuple(row['start_q']), tuple(row['end_q']), row['seconds_100'])
        if row['kind'] == 'throw':
            last = [-1.0]

            def observe(t, row=row, i=i):
                if t - last[0] >= 1.0 / fps / 4.0 - 1e-9:   # the throw plays at 1/4 speed
                    last[0] = t
                    frame(row, i, min(t / row['seconds_100'], 1.0), '  (contact physics, 1/4 speed)')
            landing = play_swing(model, data, ids, None, swing, grip, jaw_speed, hold_s=0.0,
                                 target=None, frame_observer=observe, land_z=info['target_m'][2] + 0.9)
            if isinstance(landing, dict):
                miss = np.linalg.norm(np.asarray(landing['position_m'][:2]) - np.array(info['target_m'][:2]))
                for _ in range(fps):
                    frame(row, i, 1.0, f'  -> landed {miss * 100:.1f} cm from the tag')
            holding, jaws = False, OPEN_TARGET_M
            mujoco.mj_resetData(model, data)
            place_bin(model, data, info['cup']['xy_m'], info['cup'].get('z_m', 0.0))
            continue
        if row['kind'] == 'grip':
            for k in range(max(2, int(fps * row['seconds_100'] / speedup))):
                jaws_now = OPEN_TARGET_M + (grip - OPEN_TARGET_M) * min(1.0, k / max(fps * 0.5 / speedup, 1))
                pose(np.array(row['end_q']), jaws_now)
                frame(row, i, k / max(fps * row['seconds_100'] / speedup, 1))
            holding, jaws = True, grip
            continue
        n = max(2, int(round(fps * row['seconds_100'] / speedup)))
        for k in range(n):
            pose(move.pose(k / (n - 1)), jaws)
            frame(row, i, k / (n - 1))
    writer.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--target', type=float, nargs=3, default=(1.20, 0.05, -0.88), metavar=('X', 'Y', 'Z'))
    parser.add_argument('--policy', type=Path, default=DEFAULT_POLICY)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--pick-file', type=Path, default=DEFAULT_PICK)
    parser.add_argument('--out', type=Path, default=Path('flow.mp4'))
    parser.add_argument('--json', type=Path, help='Timeline file (default: next to --out)')
    parser.add_argument('--speedup', type=float, default=6.0, help='Video speed for the arm moves (x real time at 100 %%)')
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--size', type=int, nargs=2, default=(960, 600), metavar=('W', 'H'))
    parser.add_argument('--no-video', action='store_true', help='Only print and write the timeline')
    parser.add_argument('--proposed', action='store_true',
                        help='The proposed flow (pick first, one-view perception, direct checked moves) '
                             'instead of today\'s; timed at 100 %% slider with one ENTER per phase')
    parser.add_argument('--transit-speed', type=float, default=0.25, metavar='RAD_S',
                        help='With --proposed: joint speed of the transit moves (today 0.25)')
    parser.add_argument('--min-move', type=float, default=3.0, metavar='S',
                        help='With --proposed: shortest transit move (today 3 s)')
    args = parser.parse_args(argv)

    from ur7e_throw.pick_route import load_pick
    policy, _ = _load_policy(args.policy)
    distance, angle, info = aim_target.aim_policy(policy, tuple(args.target))
    plan, settings = policy_plan(info['swing'], _settings(args.config))
    pick = load_pick(args.pick_file)
    perception, scan_pose, tag_pan = perception_moves(args.target, settings['transit'])
    if args.proposed:
        rows = timeline(proposed_moves(args.target, plan, settings, pick, args.transit_speed, args.min_move),
                        slider=1.0, prompt_per='phase')
    else:
        rows = timeline(perception + throw_moves(scan_pose, plan, settings, pick))

    print(f'Target {args.target} -> policy bin {distance:.3f} m at {angle:+.2f} deg; tag seen at pan '
          f'{math.degrees(tag_pan):.0f} deg; throw start pan {math.degrees(plan.state(0)[0][0]):.0f} deg\n')
    print(f"{'#':>3} {'phase':22s} {'move':52s} {'100%':>6s} {'now':>7s}")
    for i, r in enumerate(rows, 1):
        print(f"{i:>3} {r['phase']:22s} {r['name'][:52]:52s} {r['seconds_100']:6.1f} "
              f"{r['seconds_now'] + r['prompt_s']:7.1f}")
    by_phase = {}
    for r in rows:
        p = by_phase.setdefault(r['phase'], [0, 0.0, 0.0])
        p[0] += 1; p[1] += r['seconds_100']; p[2] += r['seconds_now'] + r['prompt_s']
    print('\nBy phase (moves, s at 100 %, s as run now):')
    for name, (n, a, b) in by_phase.items():
        print(f'  {name:22s} {n:3d}  {a:7.1f}  {b:7.1f}')
    t100 = sum(r['seconds_100'] for r in rows)
    tnow = sum(r['seconds_now'] + r['prompt_s'] for r in rows)
    print(f"  {'TOTAL':22s} {len(rows):3d}  {t100:7.1f}  {tnow:7.1f}   "
          f"({sum(1 for r in rows if r['prompt_s'])} ENTER prompts)")

    out_json = args.json or args.out.with_suffix('.json')
    out_json.write_text(json.dumps({'target_m': list(args.target), 'distance_m': distance, 'angle_deg': angle,
                                    'flow': 'proposed' if args.proposed else 'current',
                                    'transit_speed_rad_s': args.transit_speed if args.proposed else 0.25,
                                    'slider_now': 1.0 if args.proposed else SLIDER_NOW, 'prompt_s': PROMPT_S, 'rows': rows}, indent=1))
    print(f'Timeline -> {out_json}')
    if not args.no_video:
        render(rows, info['swing'], info, pick, settings, str(args.out), args.speedup, args.fps, tuple(args.size))
        print(f'Video -> {args.out}')


if __name__ == '__main__':
    main()
