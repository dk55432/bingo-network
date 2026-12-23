# PLAN

## What We Built

Bingo Buddy: a self-hosted, real-time multiplayer bingo app (FastAPI +
WebSockets) built around accessibility.
- Host console (create games, call numbers, winning patterns, announce
  winners) and phone player views with audio/vibration cues and
  high-contrast, screen-reader-friendly cards.
- Phone **card scanning**: photograph a 3-card sheet. The CNN reader
  (`READER=cnn`) finds each card's 5×5 grid, classifies every cell with
  a whole-cell CNN, and decodes under bingo column constraints (B 1–15 …
  O 61–75, unique per column). A review/correct UI comes before play,
  and corrections feed a self-auditing training corpus.
- Pattern engine, SQLite persistence, waiting room, reconnects, and a
  stable Tailscale Funnel address on an Orange Pi.

## What We Improved

Low-light scanning (Ralph loop, 2026-12-23; details in
`docs/2026-12-23-ralph-lowlight-scanning.md`):
- **Illumination flattening** before detection, so shadows and dim
  rooms no longer break the fixed brightness/colour thresholds.
- **Gridline snapping**: each card's lattice is fit to a
  lighting-normalized line map, and the CNN decides whether to keep it.
- **Header-colour-independent card detection** from the grid lines
  alone, which rescues dim gray, brown and pink sheets that used to
  come back as one garbage card.
- **Ground-truth benchmark** (`truth.json`, `tools/eval_lowlight.py`,
  and a truth floor in `test_scan_regression.py`).
- Results: ground truth 411 → 731/936 cells; synthetic low-light stress
  561 → 710/720; shadowed sheet 3 → 71/72; real samples 141 → 143/144.

## Future Roadmap

1. **Scanner, remaining low-light misses**: deskew before line
   detection (rotated sheets), a per-card perspective (keystone) lattice,
   and better recovery for the third card on yellow/pink sheets. Add new
   real dim-room photos to `truth.json` as they come in.
2. **Deploy to Vercel**: a hosted front end. Websockets and torch don't
   fit Vercel serverless, so keep the game/scan server on the Pi (or a
   container host) and put static pages and a proxy on Vercel.
3. **History charts**: per-game and per-player history (numbers called,
   wins, scan accuracy over time) rendered as charts on the host
   console. (The original brief said "food history charts", which looks
   carried over from another project; confirm the intended scope.)
4. **User preferences**: persisted per-player settings (voice/vibration,
   contrast theme, text size, auto-mark).
5. **Barcode scanning**: read the sheet's printed serial (e.g. `742989`)
   or a barcode/QR to identify a sheet instantly and cache previous
   scans.
