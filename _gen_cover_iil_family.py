"""Generate cover.svg for the IIL-family post.

Visual concept: a stack of novice rollouts drawn left-to-right as gray
wandering polylines. At sparse moments the human gates in and the
segment is replaced by a crimson chord that pulls the trajectory back
toward its centerline. The cover IS the unifying idea across DAgger,
HG-DAgger, IWR, SIRIUS, HACO and PVP: most data is novice-generated
(gray); a small, high-value fraction is human-intervention (crimson).

Aesthetic notes (Thinking Machines-inspired, matches
_gen_cover_flow_matching.py):
 - cream background, generous whitespace
 - crisp vector strokes (no hand-drawn texture)
 - a single accent color reserved for the highlighted concept
"""

import math
import os
import random

W, H = 1200, 400
MX, MY = 60, 30
N_TRAJ = 6
STEP = 6.0

random.seed(11)

centerlines = [MY + (H - 2 * MY) * (k + 0.5) / N_TRAJ for k in range(N_TRAJ)]


def build_traj(y0, phase, amp, freq):
    pts = []
    x = MX
    while x <= W - MX:
        y = (
            y0
            + amp * math.sin(freq * (x - MX) + phase)
            + 4.0 * math.sin(2.7 * freq * (x - MX) + 0.3 * phase)
        )
        pts.append((x, y))
        x += STEP
    return pts


trajectories = []
for y0 in centerlines:
    phase = random.random() * math.tau
    amp = 12.0 + random.random() * 12.0
    freq = 0.011 + random.random() * 0.005
    trajectories.append((build_traj(y0, phase, amp, freq), y0))


def pick_windows(n_pts):
    """1–2 non-overlapping intervention windows per trajectory."""
    n_int = random.choice([1, 1, 2])
    windows = []
    for _ in range(n_int):
        for _try in range(20):
            length = random.randint(8, 14)
            start = random.randint(6, n_pts - length - 6)
            end = start + length
            overlap = any(
                not (end + 3 < s or start - 3 > e) for s, e in windows
            )
            if overlap:
                continue
            windows.append((start, end))
            break
    return sorted(windows)


all_segments = []   # list of (color, [points])
markers = []        # crimson dots at intervention start

for pts, y0 in trajectories:
    wins = pick_windows(len(pts))

    new_pts = list(pts)
    is_intervention = [False] * len(pts)

    # Each intervention pulls the trajectory back toward the centerline
    # and then shifts every subsequent point by the same delta so the
    # novice resumes from the corrected state, not the original drift.
    shift = 0.0
    for (a, b) in wins:
        y_a_now = pts[a][1] + shift                # current position
        y_target = y0 + (y_a_now - y0) * 0.22      # 78% pull toward centerline

        for i in range(a, b + 1):
            t = (i - a) / max(1, b - a)
            te = 1 - (1 - t) ** 2                  # ease-out
            yi = y_a_now + (y_target - y_a_now) * te
            new_pts[i] = (pts[i][0], yi)
            is_intervention[i] = True

        new_shift = y_target - pts[b][1]
        for i in range(b + 1, len(pts)):
            new_pts[i] = (pts[i][0], pts[i][1] + new_shift)
        shift = new_shift

        markers.append((pts[a][0], y_a_now))

    # Walk along the polyline, splitting into mono-color runs. We
    # duplicate the boundary point so gray and crimson visually connect.
    cur_color = 'crimson' if is_intervention[0] else 'gray'
    cur_run = [new_pts[0]]
    for i in range(1, len(new_pts)):
        c = 'crimson' if is_intervention[i] else 'gray'
        if c != cur_color:
            cur_run.append(new_pts[i])  # share boundary point
            all_segments.append((cur_color, cur_run))
            cur_run = [new_pts[i]]
            cur_color = c
        else:
            cur_run.append(new_pts[i])
    all_segments.append((cur_color, cur_run))


def path_d(pts):
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)


parts = []
parts.append('<?xml version="1.0" encoding="UTF-8"?>')
parts.append(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
    'preserveAspectRatio="xMidYMid meet" role="img" '
    'aria-label="Six novice rollouts drawn left-to-right as gray '
    'wandering polylines; sparse crimson segments mark short human '
    'interventions that pull each trajectory back toward its '
    'centerline.">'
)
parts.append(f'<rect width="{W}" height="{H}" fill="#fdfaf5"/>')

parts.append(
    '<g stroke="#b8aea0" stroke-width="1.6" stroke-linecap="round" '
    'stroke-linejoin="round" fill="none">'
)
for color, pts in all_segments:
    if color == 'gray':
        parts.append(f'<path d="{path_d(pts)}"/>')
parts.append('</g>')

parts.append(
    '<g stroke="#dc143c" stroke-width="2.2" stroke-linecap="round" '
    'stroke-linejoin="round" fill="none">'
)
for color, pts in all_segments:
    if color == 'crimson':
        parts.append(f'<path d="{path_d(pts)}"/>')
parts.append('</g>')

parts.append('<g fill="#dc143c">')
for x, y in markers:
    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8"/>')
parts.append('</g>')

parts.append('</svg>\n')

out_path = os.path.join(
    os.path.dirname(__file__),
    'content', 'posts', 'matrices', 'iil_family', 'cover.svg',
)
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(parts))

n_crimson = sum(1 for c, _ in all_segments if c == 'crimson')
print(f'wrote {out_path}: {len(trajectories)} trajectories, '
      f'{len(markers)} interventions, {n_crimson} crimson runs')
