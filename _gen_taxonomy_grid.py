"""Generate taxonomy-grid.svg for the fast-subconscious post: a 2x2 model
taxonomy, replacing the dense markdown table.

Unlike the cover.svg generators, this is a *content* diagram (real prose,
read closely, embedded mid-article) rather than decorative art, so it must
adapt to light/dark mode. It is inlined into the page via the `inlinesvg`
shortcode (not loaded as an <img>) specifically so it can use the site's
existing --diag-* CSS custom properties (assets/css/custom.css), which
already have light/dark pairs defined for the HTML/CSS diagram kit — this
SVG just reuses those same tokens instead of inventing new ones.

Layout: two axes.
  columns — what the model consumes at a latent step: a token id, or a
            continuous vector.
  rows    — whether the step keeps the append-only / fixed-shape contract
            intact, or breaks one of those two invariants.
Four cards at the intersections; the two cards with a real `kind=` value in
LatentSpec (feedback, looped) get the crimson/primary accent, tying this
diagram back to the LatentSpec code block earlier in the post. The
recurrent-depth cell is dashed/ghosted to flag it has no current `kind`.
"""

import os

W = 720
AXIS_W = 26      # left column reserved for the rotated row labels
AXIS_H = 30      # top row reserved for the column labels
GAP = 14
CARD_W = (W - AXIS_W - 2 * GAP) // 2  # layout is [axis][gap][card][gap][card]
CARD_H = 206
H = AXIS_H + GAP + CARD_H + GAP + CARD_H + 10

COL_X = [AXIS_W + GAP, AXIS_W + GAP + CARD_W + GAP]
ROW_Y = [AXIS_H + GAP, AXIS_H + GAP + CARD_H + GAP]

COL_LABELS = ["input: a token id", "input: a continuous vector"]
ROW_LABELS = ["append-only + fixed-shape", "breaks a structural invariant"]

CARDS = [
    # (col, row, style, title, subtitle, mono_subtitle, body_lines)
    (0, 0, "plain", "Discrete CoT", "baseline", False, [
        "normal LLMs – token in, token out",
        "→ the fast path; breaks nothing",
    ]),
    (1, 0, "primary", "Feedback latent CoT", 'kind="feedback"', True, [
        "COCONUT, CODI, Soft Thinking",
        "hidden state fed back as input",
        "still 1 slot/step, 1-query shape",
    ]),
    (0, 1, "muted", "Recurrent-depth", "no current kind", False, [
        "Huginn, Loopie, Ouro",
        "loops the layer stack R× per token",
        "input stays a normal token id",
    ]),
    (1, 1, "primary", "Looped-latent", 'kind="looped"', True, [
        "LOTUS (also PCCoT, KaVa)",
        "fixed block re-forwarded R× in place",
        "prefix KV computed once, frozen",
    ]),
]

parts = []
parts.append('<?xml version="1.0" encoding="UTF-8"?>')
parts.append(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
    'width="100%" role="img" aria-label="A 2 by 2 taxonomy of latent-step '
    'mechanisms. Columns: input is a token id, or a continuous vector. '
    'Rows: append-only and fixed-shape stays intact, or a structural '
    'invariant is broken. Discrete CoT (token id, intact) is the plain '
    'baseline. Feedback latent CoT, kind=feedback (vector, intact): '
    'COCONUT, CODI, Soft Thinking. Recurrent-depth (token id, broken), no '
    'current kind: Huginn, Loopie, Ouro. Looped-latent, kind=looped '
    '(vector, broken): LOTUS, PCCoT, KaVa.">'
)

parts.append('''
<style>
  .tg-card-plain   { fill: var(--diag-node-bg); stroke: var(--diag-node-border); }
  .tg-card-primary { fill: var(--diag-node-primary-bg); stroke: var(--diag-node-primary-border); }
  .tg-card-muted   { fill: var(--diag-node-muted-bg); stroke: var(--diag-node-border); stroke-dasharray: 5 4; }
  .tg-title    { font: 600 16px var(--font-sans, sans-serif); fill: var(--diag-node-text); }
  .tg-sub      { font: italic 12.5px var(--font-sans, sans-serif); fill: var(--diag-node-sub); }
  .tg-sub-mono { font: 12.5px var(--font-mono, monospace); fill: var(--diag-node-primary-border); }
  .tg-body     { font: 12.5px var(--font-sans, sans-serif); fill: var(--diag-node-sub); }
  .tg-axis     { font: 600 12px var(--font-sans, sans-serif); fill: var(--diag-caption); letter-spacing: 0.02em; }
</style>
''')

# Column axis labels (centered above each column).
for (col_x_i, label) in zip(COL_X, COL_LABELS):
    cx = col_x_i + CARD_W / 2
    parts.append(
        f'<text x="{cx:.1f}" y="{AXIS_H - 10:.1f}" class="tg-axis" '
        'text-anchor="middle">' + label + '</text>'
    )

# Row axis labels (rotated, centered along the left of each row).
for (row_y_i, label) in zip(ROW_Y, ROW_LABELS):
    cy = row_y_i + CARD_H / 2
    x = AXIS_W / 2 + 2
    parts.append(
        f'<text x="{x:.1f}" y="{cy:.1f}" class="tg-axis" text-anchor="middle" '
        f'transform="rotate(-90 {x:.1f} {cy:.1f})">' + label + '</text>'
    )

# Cards.
for col, row, style, title, subtitle, mono, body_lines in CARDS:
    x, y = COL_X[col], ROW_Y[row]
    parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{CARD_W:.1f}" '
        f'height="{CARD_H:.1f}" rx="10" stroke-width="1.5" '
        f'class="tg-card-{style}"/>'
    )
    pad = 18
    tx = x + pad
    ty = y + 30
    parts.append(f'<text x="{tx:.1f}" y="{ty:.1f}" class="tg-title">{title}</text>')
    ty += 21
    sub_class = "tg-sub-mono" if mono else "tg-sub"
    parts.append(f'<text x="{tx:.1f}" y="{ty:.1f}" class="{sub_class}">{subtitle}</text>')
    ty += 26
    for line in body_lines:
        parts.append(f'<text x="{tx:.1f}" y="{ty:.1f}" class="tg-body">{line}</text>')
        ty += 19

parts.append('</svg>\n')

out_path = os.path.join(
    os.path.dirname(__file__),
    'content', 'posts', 'matrices', 'fast_subconscious', 'taxonomy-grid.svg',
)
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(parts))

print(f'wrote {out_path}')
