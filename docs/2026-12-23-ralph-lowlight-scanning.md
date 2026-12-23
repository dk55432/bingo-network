# 2026-12-23 — Ralph loop: low-light card scanning

Goal: make the CNN sheet scanner read accurately without blasting the
sheet with extra light (symptom: misplaced green gridlines in
`/tmp/cnn_reader_debug/overlay_*.png`, then garbage numbers).

Ran as a Ralph loop (`/ralph-loop`, max 3 iterations, completion promise
`LOWLIGHT_SCAN_IMPROVED`). Work is in `01_CNN_refactor/cnn_reader.py`,
the new `tools/eval_lowlight.py` harness, and
`01_CNN_refactor/regression_dumps/truth.json`.

## What Ralph found

1. **The two sample photos were not the real failure.** On HEAD the
   low-light photo `1797615215` already decoded 72/72 and the bright
   one `1798002573` 69/72. The overlays *were* visibly off. Part of that
   is an illusion: the blue header bar is printed over the top of row 0,
   so row 0 really does start under the header. But rows 3–5 of card 1
   were genuinely ~15 px low. The CNN was hiding sloppy geometry.
2. **Shadows kill card detection.** A synthetic low-light simulator
   (fewer photons → shot/read noise → auto-exposure gain → warm cast →
   denoise blur → JPEG, plus an optional diagonal hand/phone shadow)
   showed the real cliff. A shadow over the top card dropped the bright
   sheet to **3/72**: the header detector uses fixed brightness and
   saturation thresholds, it missed card 1, and every card shifted down
   one slot.
3. **The regression "golden" manifest was hiding garbage.** It only
   records what some earlier reader said. I hand-transcribed the real
   printed numbers for all 13 single-column sheets (`truth.json`).
   Against that ground truth the reader scored **411/936 cells**, and
   seven dim, low-colour sheets (gray, brown, pink, yellow prints in room
   light) came back as 0–2 cards of nonsense while still "passing". That
   is the user's complaint: every card detector depended on the header's
   colour or brightness, and dim, desaturated headers have neither.

## What was improved (by iteration)

**Iteration 1: lighting-invariant preprocessing and line snapping**
- `_flatten_illumination` (app path, `read_sheet_bytes`): flat-field
  correction. It estimates the paper brightness from the HSV value
  channel (morphological close + blur), then lifts shadowed or dim
  paper to the well-lit level with a hue-preserving gain (capped at 3×,
  fading to 1× on the dark desk). Downstream fixed thresholds then
  behave as they do in bright light. Opt out with `CNN_FLATTEN=0`.
- `_grid_line_maps` + `_snap_cards_to_lines`: builds a line-response map
  with black-hat filtering, divides it by local stroke energy so faint
  lines in dim areas score like crisp ones, and keeps only long
  horizontal or vertical runs. Each card's lattice is fit to an evenly
  spaced 6-line grid on that map. The fit is adopted only if line
  evidence is ≥1.25× better **and** the CNN's decoded confidence does
  not drop. Row 0's top edge is never pulled up into the header. Opt
  out with `CNN_LINE_SNAP=0`.
- Ground-truth corpus + `tools/eval_lowlight.py` harness.

**Iteration 2: header-colour-independent card detection**
- `_line_lattice_cards` / `_adopt_line_lattice_cards`: when header
  detection finds fewer than 3 cards, or a card reads poorly, cards are
  rebuilt from the grid lines alone. Each card shows 4 evenly spaced
  interior row lines and 4 column lines. If perspective or rotation
  keeps the columns from lining up down the whole page, the search uses
  horizontal bands instead. Per card slot, the CNN picks between this
  lattice, its ±1-row shifts (the header's bottom edge can pose as a
  grid line), and the original. The CNN also chooses row 0's top edge.
  A lattice is adopted only if every card reads at or above the review
  bar and the total confidence improves. Cards already reading ≥0.85
  are never dropped. Opt out with `CNN_LINE_CARDS=0`.
- Golden manifest regenerated deliberately; `test_scan_regression.py`
  gained `test_reader_ground_truth_floor` (floor 731/936).

## Results

| Benchmark | Before | After |
|---|---|---|
| Real sample photos (2 × 72 cells) | 141/144 | **143/144** |
| Synthetic low-light stress (10 runs × 72) | 561/720 | **710/720** |
| …of which shadow-over-sheet runs (bright sheet) | 3/72, 3/72 | 71/72, 71/72 |
| Ground-truth corpus, `_read_sheet` replay (13 sheets) | 411/936 | **731/936** |
| Sheets read perfectly (72/72) | 3 of 13 | **9 of 13** |
| App path (`read_sheet_bytes`) on the 8 hardest dumps | 63/576 | **365/576** |
| Latency | — | ≈ +0.5 s per scan (CPU) |

Remaining misses: `1789242343` (strongly keystoned gray sheet; columns
differ per card), `1789256643` (yellow sheet, 2 of 3 cards found),
`1789256668` (red sheet rotated ~8°: smeared line profiles; needs
deskew), and `1789256692` (pink, card 1 lattice). 2×3 six-card sheets
remain out of scope.

## How quality was verified

No design skill was available in this session, so quality was checked
three other ways instead:
- **Visual overlay review.** After each change I looked at the
  regenerated `overlay_*.png` files. On the rescued dim gray (452114)
  and pink (735781) sheets, all 25 green boxes on every card now sit on the
  printed gridlines (before: one card detected, boxes sliced across
  rows).
- **Ground truth instead of self-agreement.** Every number above is
  scored against hand-read sheet contents, not against a previous
  reader's output.
- **No regressions.** All 15 golden cases pass after the deliberate
  manifest refresh. The two real photos and every stress run are equal
  or better. Every geometry change is CNN-gated, so a clean, well-lit
  sheet keeps its old lattice.

Reproduce: `.venv/bin/python tools/eval_lowlight.py`
(`--no-stress`, `--no-regression` to trim).
