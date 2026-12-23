# CLAUDE.md — Bingo Buddy (bingo-network2)

Real-time multiplayer bingo (FastAPI + WebSockets) with phone-camera
scanning of printed 3-card bingo sheets. Primary motivation is
accessibility (deaf / hard-of-hearing / low-vision players). Self-hosted
on an Orange Pi behind Tailscale Funnel; also runs on macOS.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-cnn.txt
READER=cnn uvicorn main:app --reload --host 0.0.0.0
```

- `READER=cnn` (recommended, used in production via
  `deploy/fastapi-bingo.service.d/override.conf`), `READER=homography`,
  or the default legacy Tesseract path.
- macOS/Intel: torch 2.2.2 needs numpy<2 (`requirements.txt` pins
  numpy 1.26.4 and opencv-python-headless 4.10).
- State: SQLite at `data/bingo.sqlite3` (override `BINGO_STATE_DB`).

## Layout

| Path | What |
|---|---|
| `main.py` | FastAPI app, `/ws`, game lifecycle, persistence hooks |
| `game.py`, `player.py`, `bingo_card*.py` | Game state machine + win checks |
| `game_store.py` | SQLite snapshot / upsert |
| `winning_pattern.py`, `patterns_parser.py`, `patterns_config.txt` | Pattern engine |
| `bingo_scan.py` | `/scan-card`, `/scan-assist`, `/scan-debug/*`, card attach |
| `pipeline.py` | Legacy Tesseract CV pipeline |
| `01_CNN_refactor/cnn_reader.py` | **CNN sheet reader** (entry: `read_sheet_bytes`) |
| `01_CNN_refactor/photo_sheet_cells.py` | Header/teal + grid geometry (large, heuristic) |
| `01_CNN_refactor/regression_dumps/` | 15 normalized dumps, `manifest.json` (golden), `truth.json` (hand-verified) |
| `01_CNN_refactor/lowlight_samples/` | Same sheet in low vs bright light (raw phone JPEGs) |
| `tools/eval_lowlight.py` | Accuracy harness (real photos, low-light stress, ground truth) |
| `templates/`, `static/` | Jinja2 + vanilla JS UI |
| `docs/` | Dated work logs |

## CNN scan pipeline (current state)

`read_sheet_bytes(model, jpeg_bytes)`:
1. EXIF-correct decode → **`_flatten_illumination`** (flat-field
   correction that lifts shadowed/dim paper to the well-lit level, keeps
   hue; `CNN_FLATTEN=0` disables).
2. Header detection on the flattened original (`teal_card_bboxes`, which
   auto-detects header hue) → grid-line fallback (`grid_line_card_bboxes`).
3. `_normalize` (resize to 1257 px wide, CLAHE, luminance stretch) →
   `_read_sheet`.

`_read_sheet(model, sheet_bgr, ...)`:
1. Geometry: forced taps (assisted scan) / pre-detected boxes / auto
   `cells_from`. Last card gets the contrast-lattice re-pick.
2. **`_snap_cards_to_lines`**: fits each card's lattice to a
   lighting-normalized line map (`_grid_line_maps`). Adopted only if line
   evidence is ≥1.25× better AND CNN confidence doesn't drop. Row 0's top
   is never pulled into the header (the header is printed over row 0).
   `CNN_LINE_SNAP=0` disables.
3. **`_adopt_line_lattice_cards`** (auto scans only): if fewer than 3
   cards were found or a card reads poorly, rebuilds cards from evenly
   spaced 4-line groups (`_line_lattice_cards`), independent of header
   colour. Per slot the CNN picks the best lattice, its ±1-row shift, and
   row 0's top. `CNN_LINE_CARDS=0` disables.
4. Structure check → per-cell 75-way CNN logits → column-constrained
   decode (linear assignment per column) → refit low-confidence non-last
   cards → `needs_review` flags (blur, mean conf < 0.55, min < 0.08).
5. Always dumps `in_<ts>.png` / `overlay_<ts>.png` (and `orig_<ts>.jpg`)
   to `/tmp/cnn_reader_debug/`. **Look at the overlay first when
   debugging a misread.**

Design rule: **every geometry change is gated by the CNN's decoded
confidence**, so a clean, well-lit sheet keeps its original lattice.

## Testing

```bash
.venv/bin/python tools/eval_lowlight.py            # full accuracy report (~3 min)
.venv/bin/python tools/eval_lowlight.py --no-stress
.venv/bin/python -m pytest test_scan_regression.py  # needs: pip install pytest
.venv/bin/python -m pytest test_persistence.py test_patterns_parser.py
```

- `manifest.json` only detects *change*. `truth.json` detects
  *correctness*. `test_reader_ground_truth_floor` enforces
  `TRUTH_FLOOR = 731` of 936 cells. Raise it when accuracy improves;
  never lower it.
- Regenerate the golden manifest only after an intentional improvement:
  `.venv/bin/python test_scan_regression.py --rewrite-manifest`.
- pytest is not currently installed in `.venv`.

### Current accuracy (2026-12-23)
- Real low/bright-light photos: 143/144 cells.
- Synthetic low-light stress (noise, gain, warm cast, shadows): 710/720.
- Ground-truth corpus: 731/936 (9 of 13 sheets perfect).
- Known misses: keystoned gray sheet `1789242343`, yellow `1789256643`
  (2 of 3 cards), rotated red `1789256668`, pink `1789256692` card 1.
  2×3 six-card sheets are unsupported.

## Conventions / gotchas

- Cell model class index ≠ number (ImageFolder lexicographic order): use
  `IDX_TO_NUM` / `NUM_TO_IDX`.
- Coordinates in `/scan-assist` taps are in the `in_<ts>.png` space
  (normalized, optionally warped). Don't change that space without
  updating `warped_sheet_height`.
- `photo_sheet_cells.py` is a pile of tuned heuristics. Prefer adding
  CNN-gated refinements in `cnn_reader.py` over retuning its thresholds,
  and always re-run `tools/eval_lowlight.py`.
- Successful scans persist cell crops to `/tmp/phone_learning_pending`
  for later relabel/retrain (the eval harness disables this).
- Commit only when asked. Don't commit `data/`, `.env`, or
  `.claude/settings.local.json`.

## Next Steps

1. **User preferences**: persisted per-player settings (audio/vibration,
   contrast theme, text size, auto-mark).
2. **Barcode scanning**: read the sheet serial/barcode to identify a
   sheet instantly and reuse earlier scans.
3. Scanner follow-ups: deskew before line detection, per-card keystone
   lattice, more real dim-room photos added to `truth.json`.

See `PLAN.md` (roadmap) and `docs/2026-12-23-ralph-lowlight-scanning.md`.
