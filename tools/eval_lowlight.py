"""Low-light scan eval harness (no pytest needed).

Runs the full app path (cnn_reader.read_sheet_bytes) on raw phone photos
with hand-verified ground truth, plus the normalized regression corpus
(01_CNN_refactor/regression_dumps) through _read_sheet, and prints
per-card cell accuracy.  Side effects (pending-cell persistence) are
disabled; debug dumps still land in /tmp/cnn_reader_debug.

    .venv/bin/python tools/eval_lowlight.py [--no-regression]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CNN = REPO / "01_CNN_refactor"
sys.path.insert(0, str(CNN))
import cnn_reader  # noqa: E402

cnn_reader._persist_pending_cells = lambda *a, **k: None

FREE = (2, 2)
# Sheet 742989 (same physical sheet in both photos), row-major, None=FREE.
SHEET_742989 = [
    [[8, 22, 45, 56, 73], [6, 18, 34, 49, 65], [1, 25, None, 53, 61],
     [10, 28, 38, 59, 70], [12, 26, 32, 50, 75]],
    [[1, 20, 44, 56, 61], [15, 19, 39, 47, 68], [13, 21, None, 52, 71],
     [4, 17, 42, 60, 73], [2, 16, 36, 51, 64]],
    [[15, 16, 37, 54, 75], [3, 17, 39, 47, 74], [6, 22, None, 57, 61],
     [2, 23, 33, 49, 70], [11, 19, 41, 52, 73]],
]
PHOTOS = {
    "lowlight_1797615215": ("orig_1797615215.jpg", SHEET_742989),
    "brightlight_1798002573": ("orig_1798002573.jpg", SHEET_742989),
}
PHOTO_DIRS = [CNN / "lowlight_samples", Path("/tmp/cnn_reader_debug")]


def grid(payload, i):
    return [[c["value"] for c in row] for row in payload["cards"][i]["grid"]]


def score(payload, truth):
    if payload.get("error"):
        return 0, 72, [f"ERROR: {payload['error'][:70]}"]
    ok, notes = 0, []
    for i, tg in enumerate(truth):
        if i >= len(payload["cards"]):
            notes.append(f"card{i+1}: missing")
            continue
        g = grid(payload, i)
        n = sum(1 for r in range(5) for c in range(5)
                if (r, c) != FREE and g[r][c] == tg[r][c])
        ok += n
        rv = payload["cards"][i].get("needs_review")
        notes.append(f"card{i+1}: {n}/24{' (review)' if rv else ''}")
    return ok, 72, notes


def simulate_low_light(bgr, k, shadow=False, seed=0):
    """Approximate a dimmer room as a phone camera records it: fewer
    photons (scale by k) -> sensor shot+read noise -> auto-exposure gain
    back up (amplifying noise) -> warm white-balance drift -> phone
    denoise blur -> JPEG.  shadow=True adds a diagonal hand/phone shadow
    falloff across the sheet (the typical real low-light failure)."""
    rng = np.random.default_rng(seed)
    x = bgr.astype(np.float32) / 255.0
    x = x ** 2.2  # to linear
    H, W = x.shape[:2]
    if shadow:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        ramp = np.clip((xx / W + yy / H) / 2.0, 0, 1)
        x *= (0.35 + 0.65 * ramp)[..., None]
    photons = 400.0 * k
    x = rng.poisson(np.clip(x, 0, 1) * photons).astype(np.float32) / photons
    x += rng.normal(0, 0.004 / max(k, 0.05), x.shape).astype(np.float32)
    x = np.clip(x / max(np.percentile(x, 99), 1e-3), 0, 1)  # auto-exposure
    x *= np.array([0.85, 0.97, 1.08], np.float32)  # warm tungsten cast
    x = np.clip(x, 0, 1) ** (1 / 2.2)
    out = (x * 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0.8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes()


STRESS = [(0.5, False), (0.25, False), (0.12, False),
          (0.5, True), (0.25, True)]


def main():
    model = cnn_reader.load_model()
    tot = 0
    for name, (fn, truth) in PHOTOS.items():
        p = next((d / fn for d in PHOTO_DIRS if (d / fn).is_file()), None)
        if p is None:
            print(f"{name}: photo {fn} not found"); continue
        payload = cnn_reader.read_sheet_bytes(model, p.read_bytes())
        ok, n, notes = score(payload, truth)
        tot += ok
        print(f"PHOTO {name}: {ok}/{n}  {'  '.join(notes)}  "
              f"overlay={payload.get('debug', {}).get('dump_overlay')}",
              flush=True)
    print(f"PHOTO TOTAL {tot}/{24*3*len(PHOTOS)}")
    if "--no-stress" not in sys.argv:
        stot = n_runs = 0
        for name, (fn, truth) in PHOTOS.items():
            p = next((d / fn for d in PHOTO_DIRS if (d / fn).is_file()), None)
            if p is None:
                continue
            img = cnn_reader.load_photo_bytes(p.read_bytes())
            for k, sh in STRESS:
                data = simulate_low_light(img, k, sh)
                payload = cnn_reader.read_sheet_bytes(model, data)
                ok, n, notes = score(payload, truth)
                stot += ok
                n_runs += 1
                print(f"STRESS {name} k={k}{' shadow' if sh else ''}: "
                      f"{ok}/{n}  {'  '.join(notes)}  "
                      f"overlay={payload.get('debug', {}).get('dump_overlay')}",
                      flush=True)
        print(f"STRESS TOTAL {stot}/{72*n_runs}")
    if "--no-regression" in sys.argv:
        return
    dump = CNN / "regression_dumps"
    man = json.loads((dump / "manifest.json").read_text())
    truth = json.loads((dump / "truth.json").read_text())
    got_t = n_t = 0
    bad = 0
    for ts, exp in sorted(man.items()):
        pl = cnn_reader._read_sheet(model, cv2.imread(str(dump / f"in_{ts}.png")))
        tg = truth.get(ts)
        if isinstance(tg, str):
            tg = truth[tg]
        if tg is not None:
            # Ground truth: score every printed cell (72 per sheet).  A
            # partial read is matched card-by-card to the truth card it
            # best agrees with (order-free), so missing cards score 0.
            cards = [] if pl.get("error") else [grid(pl, i) for i in
                                                 range(len(pl["cards"]))]
            ok = 0
            used = set()
            per = []
            for g in cards:
                best = (-1, None)
                for j, t in enumerate(tg):
                    if j in used:
                        continue
                    n = sum(1 for r in range(5) for c in range(5)
                            if (r, c) != FREE and g[r][c] == t[r][c])
                    best = max(best, (n, j))
                if best[1] is not None:
                    used.add(best[1])
                    ok += best[0]
                    per.append(f"{best[0]}")
            got_t += ok
            n_t += 72
            print(f"TRUTH {ts}: {ok}/72 cards={len(cards)} per={per}"
                  f"{' err=' + pl['error'][:40] if pl.get('error') else ''}",
                  flush=True)
            continue
        got_err = pl.get("error")
        same = (len(pl.get("cards", [])) == exp["cards"]
                and (got_err is None) == (exp["error"] is None)
                and all(grid(pl, i) == g for i, g in enumerate(exp["grids"])))
        if not same:
            bad += 1
            print(f"GOLDEN-DIFF {ts}: cards={len(pl.get('cards', []))} "
                  f"(exp {exp['cards']}) err={str(got_err)[:50]}")
    print(f"TRUTH TOTAL {got_t}/{n_t}   (2x3 sheets vs golden: "
          f"{bad} differ)")

if __name__ == "__main__":
    main()
