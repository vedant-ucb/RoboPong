"""All throws in a folder on one side view: run each through the MuJoCo contact sim, headless.

    python3 src/ur7e_sim/view_family.py                                   # config/range_v6
    python3 src/ur7e_sim/view_family.py --dir src/ur7e_throw/config/Nov21 --out family.html

Writes one self-contained HTML page (no matplotlib needed): the ball's path for every config,
in the hand during the swing (thin) and in flight (thick), with the landing distances and the
knobs of each file. Open it in any browser.
"""
import argparse
import html
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import play_fitted as pf  # noqa: E402

DEFAULT_DIR = ROOT.parent / 'ur7e_throw' / 'config' / 'range_v6'
# Sequential blue ramp, light (short) to dark (long), readable on light and dark backgrounds.
RAMP = ['#9ecae1', '#83b9db', '#6aa8d4', '#5397cc', '#3f86c2', '#2f75b5', '#2364a6', '#1a5494', '#134581', '#0d376d']


def run(path, range_m=None, base_angle_deg=None):
    report, samples = pf.play(config_path=path, show=False, range_m=range_m, base_angle_deg=base_angle_deg)
    sep = (report.get('separation') or {}).get('time_s', math.inf)
    held = [s['ball_position_m'] for s in samples if s['event'] == 'trace' and s['time_s'] < sep]
    flight = [s['ball_position_m'] for s in samples if s['event'] in ('separation', 'trace', 'landing')
              and s['time_s'] >= sep]
    landing = report.get('landing')
    raw = yaml.safe_load(Path(path).read_text())
    level = raw.get('throw_level') or {}
    if range_m is not None:
        from ur7e_throw.whip import load_whip
        info = load_whip(path, range_m, base_angle_deg)[1]['throw_level']
        level = {'reach_m': round(info['reach_m'], 4), 'speed_fraction': round(info['speed_fraction'], 4)}
    return {
        'name': (Path(path).stem if range_m is None else f'--range {range_m:g}')
                + (f' --base-angle {base_angle_deg:g}' if base_angle_deg is not None else ''),
        'held': held, 'flight': flight,
        'heading': (math.degrees(math.atan2(landing['ball_position_m'][1], landing['ball_position_m'][0]))
                    if landing else None),
        'distance': math.hypot(*landing['ball_position_m'][:2]) if landing else None,
        'speed': (report.get('separation') or {}).get('speed_m_s'),
        'duration': report['duration_s'],
        'level': level,
        'slowed': bool((report.get('robot_playback') or {}).get('limited')),
        'held_ok': report['held_until_open_command'],
    }


def page(rows, title):
    W, H, m = 900, 420, {'l': 50, 'r': 20, 't': 20, 'b': 36}
    # Each throw is drawn along its own landing direction (turned throws are not foreshortened).
    def along(r):
        end = (r['flight'] or r['held'] or [[1.0, 0.0, 0.0]])[-1]
        n = math.hypot(end[0], end[1]) or 1.0
        u = (end[0] / n, end[1] / n)
        return [[p[0] * u[0] + p[1] * u[1], 0.0, p[2]] for p in r['held']], \
               [[p[0] * u[0] + p[1] * u[1], 0.0, p[2]] for p in r['flight']]
    for r in rows:
        r['held_2d'], r['flight_2d'] = along(r)
    pts = [p for r in rows for p in r['held_2d'] + r['flight_2d']]
    xmin, xmax = min(0.0, *(p[0] for p in pts)), max(2.0, *(p[0] for p in pts)) * 1.03
    zmax = max(1.5, *(p[2] for p in pts)) * 1.08
    sx = lambda x: m['l'] + (x - xmin) / (xmax - xmin) * (W - m['l'] - m['r'])
    sz = lambda z: H - m['b'] - z / zmax * (H - m['t'] - m['b'])
    poly = lambda p, attrs: (f'<polyline fill="none" {attrs} points="'
                             + ' '.join(f'{sx(q[0]):.1f},{sz(q[2]):.1f}' for q in p) + '"/>') if p else ''
    grid = ''
    x = math.ceil(xmin * 4) / 4
    while x <= xmax:
        grid += (f'<line x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{m["t"]}" y2="{H - m["b"]}" class="g"/>'
                 f'<text x="{sx(x):.1f}" y="{H - 14}" text-anchor="middle">{x:.2f}</text>')
        x += 0.25
    z = 0.0
    while z <= zmax:
        grid += (f'<line x1="{m["l"]}" x2="{W - m["r"]}" y1="{sz(z):.1f}" y2="{sz(z):.1f}" class="g"/>'
                 f'<text x="{m["l"] - 6}" y="{sz(z) + 4:.1f}" text-anchor="end">{z:.1f}</text>')
        z += 0.25
    curves, table = '', ''
    for i, r in enumerate(rows):
        c = RAMP[min(int(i * (len(RAMP) - 1) / max(len(rows) - 1, 1)), len(RAMP) - 1)]
        tip = html.escape(f"{r['name']}: {r['distance']:.3f} m" if r['distance'] else r['name'])
        curves += (f'<g><title>{tip}</title>' + poly(r['held_2d'], f'stroke="{c}" stroke-width="1.2" opacity=".7"')
                   + poly(r['flight_2d'], f'stroke="{c}" stroke-width="2.4"'))
        if r['flight_2d']:
            end = r['flight_2d'][-1]
            curves += f'<circle cx="{sx(end[0]):.1f}" cy="{sz(end[2]):.1f}" r="4" fill="{c}" stroke="var(--bg)" stroke-width="1.5"/>'
        curves += '</g>'
        lvl = r['level']
        table += (f'<tr><td><span class="sw" style="background:{c}"></span>{html.escape(r["name"])}</td>'
                  f'<td>{lvl.get("reach_m", "—")}</td><td>{lvl.get("speed_fraction", "—")}</td>'
                  f'<td><b>{r["distance"]:.3f}</b></td><td>{r["heading"]:+.1f}</td>' if r['distance'] else '<td>—</td><td>—</td>')
        table += (f'<td>{r["speed"]:.2f}</td><td>{r["duration"]:.2f}</td>'
                  f'<td>{"slowed" if r["slowed"] else "no"}</td><td>{"yes" if r["held_ok"] else "NO"}</td></tr>')
    svg = (f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Side view of every throw">{grid}'
           f'<line x1="{m["l"]}" x2="{W - m["r"]}" y1="{sz(0):.1f}" y2="{sz(0):.1f}" class="floor"/>{curves}'
           f'<text x="{W - m["r"]}" y="{m["t"] + 12}" text-anchor="end">distance along each throw (m), height (m) up</text></svg>')
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Throw Family</title><style>
:root{{--bg:#f6f5f1;--card:#fff;--fg:#1b1d21;--mut:#676c75;--line:#dcd9d0}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#121417;--card:#1b1e23;--fg:#e8e6df;--mut:#9aa0a8;--line:#30343b;color-scheme:dark}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}}
.wrap{{max-width:960px;margin:0 auto;padding:16px}} h1{{font-size:18px;margin:0 0 4px}} .mut{{color:var(--mut);font-size:13px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin-top:12px;overflow-x:auto}}
svg text{{fill:var(--mut);font-size:11px}} .g{{stroke:var(--fg);stroke-opacity:.08}} .floor{{stroke:var(--fg);stroke-opacity:.5}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}
td,th{{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right}} td:first-child,th:first-child{{text-align:left}}
.sw{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}}
</style></head><body><div class="wrap"><h1>{html.escape(title)}</h1>
<div class="mut">MuJoCo contact sim, each throw as the robot plays it (robot_limits). Thin: the ball in the hand during the swing. Thick: its flight. Hover a curve for its file.</div>
<div class="card">{svg}</div>
<div class="card"><table><tr><th>config</th><th>reach_m</th><th>speed_fraction</th><th>landing (m)</th><th>heading (deg)</th><th>ball at release (m/s)</th><th>swing (s)</th><th>robot slows it</th><th>held until open</th></tr>{table}</table></div>
</div></body></html>'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', type=Path, default=DEFAULT_DIR)
    ap.add_argument('--config', type=Path, help='one config with a throw_ranges: table: plot every table row')
    ap.add_argument('--ranges', type=float, nargs='+', help='with --config: these distances instead of the table rows')
    ap.add_argument('--angles', type=float, nargs='+', metavar='DEG',
                    help='with --config: these base angles (each at --ranges, or at the default range)')
    ap.add_argument('--out', type=Path, help='HTML file to write (default: ur7e_sim/outputs/<name>_family.html)')
    args = ap.parse_args()
    rows = []
    if args.config:
        raw = yaml.safe_load(args.config.read_text())
        if not isinstance(raw.get('throw_ranges'), dict):
            raise SystemExit(f'{args.config.name} has no throw_ranges: table')
        if args.angles:
            ranges = args.ranges or [float(raw['throw_ranges'].get('default_m', raw['throw_ranges']['table'][0]['range_m']))]
        else:
            ranges = args.ranges or [float(r['range_m']) for r in raw['throw_ranges']['table']]
        for a in (args.angles or [None]):
            for r in ranges:
                print(f'  --range {r:g}' + (f' --base-angle {a:g}' if a is not None else '') + ' ...', flush=True)
                rows.append(run(args.config, r, a))
        name = args.config.stem
    else:
        files = sorted(args.dir.glob('*.yaml'))
        if not files:
            raise SystemExit(f'No .yaml files in {args.dir}')
        for f in files:
            print(f'  {f.name} ...', flush=True)
            rows.append(run(f))
        name = args.dir.name
    rows.sort(key=lambda r: r['distance'] or 0.0)
    out = args.out or ROOT / 'outputs' / f'{name}_family.html'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(rows, f'{name}: {len(rows)} throws'))
    for r in rows:
        print(f"  {r['name']:28s} {r['distance'] or float('nan'):.3f} m")
    print(out)


if __name__ == '__main__':
    main()
