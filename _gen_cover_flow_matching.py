"""Generate cover.svg for the flow-matching post.

Visual concept: a grid of small arrows whose orientations follow a
transport vector field carrying a Gaussian prior on the left into a
bimodal data distribution on the right. One streamline is highlighted
in crimson, echoing the 'matched flow' of a single particle.

Aesthetic notes (Thinking Machines-inspired):
 - cream background, generous whitespace
 - crisp digital vector strokes (no hand-drawn texture)
 - the cover IS the concept: every arrow is one sample of the
   learned velocity field
"""

import math
import os

W, H = 1200, 400
MX, MY = 60, 30                # outer margins — kept tight so the arrow grid
                               # fills the viewBox at roughly the same density
                               # as automated_science/cover.svg. Otherwise the
                               # interior whitespace renders as extra padding
                               # under the cover figure on the page.
COLS, ROWS = 22, 7
CW = (W - 2 * MX) / COLS
CH = (H - 2 * MY) / ROWS

# Target data modes (right side, bimodal)
MODE_TOP_Y = MY + 1.3 * CH
MODE_BOT_Y = MY + 5.7 * CH


def velocity(x, y):
    """Return (vx, vy) of the transport flow at (x, y)."""
    target_y = MODE_TOP_Y if y < H / 2 else MODE_BOT_Y
    vx = 1.0
    # vertical pull toward the assigned mode, stronger as we move right
    t = (x - MX) / (W - 2 * MX)
    vy = (target_y - y) / max(120.0, W - x) * (0.5 + 1.4 * t)
    return vx, vy


def arrow_d(x, y, angle, length=22.0, head=5.5):
    """SVG path 'd' for one arrow centered at (x, y), oriented at angle."""
    dx = length * math.cos(angle) / 2
    dy = length * math.sin(angle) / 2
    x1, y1 = x - dx, y - dy
    x2, y2 = x + dx, y + dy
    hx1 = x2 - head * math.cos(angle - math.pi / 6)
    hy1 = y2 - head * math.sin(angle - math.pi / 6)
    hx2 = x2 - head * math.cos(angle + math.pi / 6)
    hy2 = y2 - head * math.sin(angle + math.pi / 6)
    return (
        f"M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}"
        f"M{hx1:.1f} {hy1:.1f}L{x2:.1f} {y2:.1f}L{hx2:.1f} {hy2:.1f}"
    )


# 1) Build the arrow grid
arrows = []
for col in range(COLS):
    for row in range(ROWS):
        x = MX + CW * (col + 0.5)
        y = MY + CH * (row + 0.5)
        vx, vy = velocity(x, y)
        angle = math.atan2(vy, vx)
        arrows.append((x, y, angle, col, row))

# 2) Integrate one streamline (the highlighted trajectory) from left-center
sx, sy = MX + CW * 0.5, H / 2 - 6  # slightly above center → routes to top mode
streamline = [(sx, sy)]
step = 6.0
while sx < W - MX:
    vx, vy = velocity(sx, sy)
    n = math.hypot(vx, vy)
    sx += vx / n * step
    sy += vy / n * step
    streamline.append((sx, sy))

# 3) Pick one arrow per column whose center is closest to the streamline
hl = set()
by_col = {}
for i, (x, y, a, col, row) in enumerate(arrows):
    by_col.setdefault(col, []).append(i)

for col, idxs in by_col.items():
    # Find streamline point in this column band
    col_x = MX + CW * (col + 0.5)
    target_y = None
    best_d = 1e9
    for px, py in streamline:
        d = abs(px - col_x)
        if d < best_d:
            best_d = d
            target_y = py
    if target_y is None:
        continue
    # pick the arrow in this column whose y is closest to target_y
    best_i, best_dy = None, 1e9
    for i in idxs:
        _, ay, *_ = arrows[i]
        dy = abs(ay - target_y)
        if dy < best_dy:
            best_dy = dy
            best_i = i
    if best_i is not None and best_dy < CH * 0.55:
        hl.add(best_i)

# 4) Emit SVG
parts = []
parts.append('<?xml version="1.0" encoding="UTF-8"?>')
parts.append(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
    'preserveAspectRatio="xMidYMid meet" role="img" '
    'aria-label="A grid of small arrows visualizing the velocity field '
    'of a flow-matching model: arrows transport samples from a Gaussian '
    'prior on the left to a bimodal data distribution on the right. One '
    'streamline is highlighted in crimson.">'
)
parts.append(f'<rect width="{W}" height="{H}" fill="#fdfaf5"/>')

# Gray field
parts.append(
    '<g stroke="#b8aea0" stroke-width="1.25" stroke-linecap="round" '
    'stroke-linejoin="round" fill="none">'
)
for i, (x, y, a, *_rest) in enumerate(arrows):
    if i in hl:
        continue
    parts.append(f'<path d="{arrow_d(x, y, a)}"/>')
parts.append('</g>')

# Crimson highlighted streamline arrows
parts.append(
    '<g stroke="#dc143c" stroke-width="1.9" stroke-linecap="round" '
    'stroke-linejoin="round" fill="none">'
)
for i, (x, y, a, *_rest) in enumerate(arrows):
    if i in hl:
        parts.append(f'<path d="{arrow_d(x, y, a, length=26, head=6.5)}"/>')
parts.append('</g>')

parts.append('</svg>\n')

out_path = os.path.join(
    os.path.dirname(__file__),
    'content', 'posts', 'matrices', 'flow_matching_views', 'cover.svg',
)
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(parts))

print(f'wrote {out_path}: {len(arrows)} arrows, {len(hl)} highlighted')
