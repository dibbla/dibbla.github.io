"""Generate cover.svg for the fast-subconscious post.

Visual concept: many requests' decode streams drawn as dense, gently
wandering gray polylines filling the whole canvas (one per row) — the
ordinary append-only path every inference engine assumes, in constant
left-to-right motion. At a handful of sparse points, a line pauses its
rightward motion and draws a small crimson spiral knot in place — several
loops layered on the same span — before resuming its wander rightward from
that same point. That knot IS the post's thesis: the KV is overwritten in
place, not appended, and the cursor does not move, while everything else on
the page just keeps flowing forward.

Aesthetic notes (Thinking Machines-inspired, matches
_gen_cover_iil_family.py / _gen_cover_flow_matching.py):
 - cream background, generous whitespace at the edges but a dense field
   filling the interior (not a sparse diagram)
 - crisp digital vector strokes (no hand-drawn texture)
 - a single accent color (crimson) reserved for the sparse highlighted
   mechanism; everything else is gray
"""

import math
import os
import random

W, H = 1200, 400
MX, MY = 60, 26
N_ROWS = 15
STEP = 5.0

random.seed(7)

centerlines = [MY + (H - 2 * MY) * (k + 0.5) / N_ROWS for k in range(N_ROWS)]


def build_traj(y0, phase, amp, freq):
    pts = []
    x = MX
    while x <= W - MX:
        y = (
            y0
            + amp * math.sin(freq * (x - MX) + phase)
            + 3.0 * math.sin(2.6 * freq * (x - MX) + 0.4 * phase)
        )
        pts.append((x, y))
        x += STEP
    return pts


trajectories = []
for y0 in centerlines:
    phase = random.random() * math.tau
    amp = 7.0 + random.random() * 9.0
    freq = 0.010 + random.random() * 0.006
    trajectories.append((build_traj(y0, phase, amp, freq), y0))

# Sparse fraction of rows get one spiral knot each — "a small, high-value
# fraction of steps are a loop; most are plain decode."
knot_rows = sorted(random.sample(range(N_ROWS), 6))


def make_knot(cx, cy, n_pts, turns, radius):
    """A closed spiral scribble centered at (cx, cy): starts and ends at the
    center so it splices cleanly into the surrounding polyline, radius rises
    then falls (sin envelope) while the angle spins through `turns` turns."""
    pts = []
    for i in range(n_pts + 1):
        t = i / n_pts
        r = radius * math.sin(math.pi * t)
        a = t * turns * math.tau - math.pi / 2
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a) * 0.82))
    return pts


all_segments = []  # list of (color, [points])

for row_i, (pts, y0) in enumerate(trajectories):
    if row_i not in knot_rows:
        all_segments.append(('gray', pts))
        continue

    n = len(pts)
    length = random.randint(9, 13)
    start = random.randint(int(n * 0.22), int(n * 0.78) - length)
    end = start + length

    cx, cy = pts[start][0], pts[start][1]
    turns = random.choice([1.4, 1.7, 2.0])
    radius = 13.0 + random.random() * 7.0
    knot_pts = make_knot(cx, cy, length * 3, turns, radius)

    # After the knot, the row resumes its wander from the same x it paused
    # at — so shift every later point left by the x-span it would otherwise
    # have advanced during [start, end].
    dx = pts[end][0] - pts[start][0]
    tail = [(x - dx, y) for x, y in pts[end:]]

    all_segments.append(('gray', pts[: start + 1]))
    all_segments.append(('crimson', knot_pts))
    if tail:
        all_segments.append(('gray', tail))


def path_d(pts):
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)


parts = []
parts.append('<?xml version="1.0" encoding="UTF-8"?>')
parts.append(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
    'preserveAspectRatio="xMidYMid meet" role="img" '
    'aria-label="Fifteen gently wandering gray polylines fill the canvas, '
    'each one a request\'s ordinary left-to-right decode stream. At a few '
    'sparse points a line pauses and traces a small crimson spiral knot in '
    'place — several loops over the same span — before resuming its '
    'wander rightward from that same point.">'
)
parts.append(f'<rect width="{W}" height="{H}" fill="#fdfaf5"/>')

parts.append(
    '<g stroke="#b8aea0" stroke-width="1.4" stroke-linecap="round" '
    'stroke-linejoin="round" fill="none">'
)
for color, pts in all_segments:
    if color == 'gray' and len(pts) > 1:
        parts.append(f'<path d="{path_d(pts)}"/>')
parts.append('</g>')

parts.append(
    '<g stroke="#dc143c" stroke-width="1.9" stroke-linecap="round" '
    'stroke-linejoin="round" fill="none">'
)
for color, pts in all_segments:
    if color == 'crimson':
        parts.append(f'<path d="{path_d(pts)}"/>')
parts.append('</g>')

parts.append('</svg>\n')

out_path = os.path.join(
    os.path.dirname(__file__),
    'content', 'posts', 'matrices', 'fast_subconscious', 'cover.svg',
)
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(parts))

print(f'wrote {out_path}: {len(trajectories)} rows, '
      f'{len(knot_rows)} spiral knots at rows {knot_rows}')
