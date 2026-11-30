# Per-draw cost regression hunt (perdraw lane, 2026-11-28)

The question: b2-ctrl measured 71.0 µs/draw (351.4 ms @ 4,716 draws), and the live title bar read 267.8 ms @ 2,526
draws (~106 µs/draw). Did a switch add host cost per draw?

## Verdict: no regression. Keep the recipe as it is.

- **No recipe switch and no code change since b2-ctrl adds cost per draw.** On one exe, the cell save and the play7
  route, the current recipe (`pd-r`, the live 1080p default) costs **40.3 µs per extra draw** against **47–49** for
  b2-ctrl's switch set (`pd-c2`). At equal draws it is **127 ms/frame faster**, and only 16 of its 527 frames sit above
  the b2 set's line.
- **b2-ctrl's own exe** (`pd-xc`, b2 set) matches the deployed exe with the same switches within noise: −5 to +16 ms at
  equal draws, 48–55 µs/draw.
- **"µs/draw" is a ratio**, ms/frame ÷ draws/frame (the drawcost field and the title bar). The fixed per-frame part is
  spread over the draws, so the ratio climbs as draws fall. Inside b2-ctrl itself it ran from 65 µs/draw at 5,404 draws
  to 244 µs/draw at 1,129. 106 µs at 2,526 draws and 71 µs at 4,716 lie on one line.
- **The live session sits on b2-ctrl's own line.** `play-now`, 14:41–14:50Z: per-frame fit 111.7 ms + 56.0 µs/draw
  over 2,128 frames. That predicts 253 ms at 2,526 draws. Its frames sit −1.3 ms (median) from b2-ctrl's per-frame line.
  The title bar is the mean over the frames since the last caption, a 1–2 s window.
- **Read per-draw cost as a slope, or as ms at matched draws, never as the ratio.** `perdraw/perdraw-ab.py` does both.

## The boots

All on `lights2/perdraw/victory.exe` (the deployed exe, sha256 `4633f102…`, file name kept so the Metal cache stays
warm), except `pd-xc`. Common to all: save `5k6/seed-data` (cell), play7 route, 600 s, seed `lights2/perdraw/seed`
(clone of `seed-l2` after l2-warm-b: key 57990ba9 with DESCRIPTOR_AS_DATA=0 and =1 translations), and
`VICTORY_DRAWCOST=1 VICTORY_DRAWCOST_AB=30 VICTORY_DRAWCOST_STAGES=3`. Every boot was warm, made under 200 pipelines
and logged "COMPILE END" by world+5 s. There were no crashes, no dumps, and the GPU reaper was clean after each.

| arm | switches | world frames | per-frame fit (w+300.., ≥300 draws) | vs pd-c2 at equal draws | matched 90-frame bins vs pd-c2 |
|---|---|---:|---|---|---|
| `pd-c2` | b2-ctrl's set: `VICTORY_OUTPUT=1280x720`, all post-b2 switches off, RAM marks and GPU budget at code defaults | 1,547 | 151.3 ms + 47.4 µs/draw (±2.9) | reference | — |
| `pd-xc` | pd-c2's set on **b2-ctrl's exe** (`batch2/victory-viewcache.exe` 5132a310…, key c68b7a74) | 1,622 | 148.9 ms + 52.4 µs/draw (±3.0) | −0.2 / −1.0 / −5.4 ms (w+660..: +6 / +13 / +16) | +10 to +26 ms; 660–800 fewer draws on the route |
| `pd-r720` | recipe + `VICTORY_OUTPUT=1280x720`, staged | 1,684 | stage 2 (full recipe): 115.0 ms + 41.0 µs/draw (±2.7) | stage 2: **−63.8 ms** (64/419 frames above) | stage 2: −46.9 ms raw, −73.2 at equal draws (11/13 bins lower) |
| `pd-r` | recipe defaults (1080p output, as played), staged | 1,969 | stage 2: 71.2 ms + 40.3 µs/draw (±2.7) | stage 2: **−127.2 ms** (16/527 above) | stage 2: −96.2 ms raw, −100.9 at equal draws (13/13 lower) |
| `pd-c` | as pd-c2 (first try) | 2,364 | excluded (see the side findings) | — | — |

Stages, with `abK` on in stages K and up: stage 0 = recipe minus the protect/prepare stack and the EXACT trio; stage 1 =
+ `PREPARE_KEEP EXACT_OUTSIDE PROTECT_KNOWN/MARK/OWN`; stage 2 = + `EXACT_PAGES/BATCH/KEEP` (the full recipe). In
pd-c/pd-c2/pd-xc the stages are labels only: those pairs are the noise floor.

Frame-time medians (ms) by draws/frame, per frame (frames counted in brackets):

| arm | 1k | 2k | 3k | 4k | 5k | 6k | 7k | 8k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pd-c2 (b2 set, deployed exe) | 216 (80) | 271 (180) | 308 (261) | 344 (286) | 380 (159) | 469 (68) | 511 (50) | 603 (38) |
| pd-xc (b2 set, b2-ctrl's exe) | 226 (158) | 250 (412) | 374 (139) | 385 (199) | 394 (121) | 494 (64) | 545 (31) | 568 (25) |
| pd-r720 stage 2 (recipe, 720p) | 154 (55) | 221 (45) | 242 (77) | 302 (64) | 341 (72) | 442 (32) | 443 (24) | 446 (21) |
| pd-r stage 2 (recipe, 1080p) | 154 (49) | 178 (24) | 215 (42) | 234 (285) | 264 (70) | 433 (15) | 419 (13) | 408 (19) |
| pd-r stage 0 (minus stack and EXACT) | 166 (57) | 214 (16) | 237 (51) | 272 (280) | 318 (73) | 388 (24) | – | 460 (15) |

## The bisect

**In-boot pairs** (a stage K+1 period right after a stage K period; ms at equal draws from the boot's per-frame fit):

| step | pd-r (1080p) | pd-r720 (720p) | noise floor (identical stages) |
|---|---|---|---|
| + protect/prepare stack (st0→1) | **−25.7 ms** (15/18 lower); submit −28.0 (16/18), record prep −77.6 (14/18) | +2.4 ms (7/15) | pd-c2 +9.1 (6/14), pd-c +1.2 (6/15) |
| + EXACT trio (st1→2) | **−16.2 ms** (13/18); record prep −86.7 (17/18), mirrors −133 (17/18) | **−50.8 ms** (11/15); record prep −156 (15/15), mirrors −204 (15/15) | pd-c2 −11.7 (9/13), pd-c −5.6 (9/15) |

**The switches that cannot be staged** (`DESCRIPTOR_AS_DATA`, `PLACED_AT_ONCE=keep`, `VIEW_INDEX_RECENT`,
`FLICKER_WATCH`, `RAM_LOW/RAM_FREE`, `GPU_BUDGET_MB`): recipe stage 0 against pd-c2 is −29.3 ms at equal draws at
720p (bins −13.1) and −86.1 ms at 1080p (bins −62.0). The group is a win, and the memory record points at the caps:

| arms (w+300.., vm samples every 5 s) | compressions / decompressions per 5 s | pageouts per 5 s | memory level | GPU | wired |
|---|---|---|---|---|---|
| b2 set (pd-c, pd-c2) | 47–58k / 43–55k | 361–565 | 22–23 | 11.9–12.1 GiB | 13.4–13.5 GiB |
| recipe (pd-r720, pd-r) | 7.6–9.2k / 6.7–7.6k | 102–132 | 32–33 | 10.0–10.4 GiB | 11.6–12.0 GiB |

So no switch needs a different default. The protect/prepare stack, the EXACT trio and the memory caps all measured
neutral or better.

## Output size: not the cause, no change

b2-ctrl (and 5k6-1) set `VICTORY_OUTPUT=1280x720`. The recipe never has, so every recipe boot presents a 1920×1080
title plane (render 960×540) that is then scaled to the 1280×720 present. In this pair the 1080p arm (`pd-r`) was
**faster** than the 720p arm (`pd-r720`) at equal draws in all three stages, by 45–60 ms, with the same memory traffic.
GPU fence wait was 6–10 ms higher at 1080p, as expected. This rests on one pair and is unexplained (FSR4, the upscaler
and the render-scale patches log identically). It is no case for adding `VICTORY_OUTPUT` to the recipe.

## Side findings

1. **pd-c went dark after the world's first frame.** For 830 frames the title presented 2–3 draws/frame at 33 ms, a
   black screen (capture mean 4.3) that then faded in. It is the only one of 20 boots checked to do so, and it ran at
   0.06 GiB free, memory level 23 and 47k compressions per 5 s: a slow intro prestream under the b2 set's memory load.
   The route's first eight holds fired into it, so pd-c's camera path differs from every other arm. It is excluded and
   was repeated as pd-c2 (no dark stretch). **`lights2/drive-perdraw.py` now pauses the route while the title is dark**
   (a drawcost period under 20 draws after the world's first frame). It then moves the remaining holds by the dark
   stretch's length, and logs `DARK` / `route resumed`.
2. **The lights2-era A/B seeds were cold.** `lights2/seed-ab` holds only shader key `b9e5a64b5e8307e3`; the deployed exe
   uses `57990ba95a01fcc1`. So nopr-1, ex-ab-1..3 and acc-* logged `shaders_cached=0 shaders_translated≈3,320` and
   ~2,630 pipelines made. Translation ends ~15 s after the world's first frame, so their late-world numbers stand.
   **Seed future A/Bs from `lights2/perdraw/seed`** (key 57990ba9, both DESCRIPTOR_AS_DATA forms).
3. **The live session cannot be windowed by world frames.** Without `VICTORY_CAPTURE_WORLD` there is no "world's first
   frame" line; `perdraw-ab.py LOG=LABEL@FRAME` takes the frame by hand (play-now: 2080).

## Files

- Report tool: `lights2/perdraw/perdraw-ab.py [--from W0] [--to W1] [--min-draws N] [--ref LABEL:STAGE] LOG[=LABEL[@WORLD]] ...`
  It gives per-stage period and per-frame fits, draw buckets, residuals against a reference line, matched world-offset
  bins and in-boot adjacent-stage pairs.
- Runners: `lights2/run-perdraw.sh` (pd-c, pd-r720) and `lights2/run-perdraw2.sh adopt` (pd-r, pd-c2, pd-xc; it took the
  lock over between arms). Driver: `lights2/drive-perdraw.py` (owner `opus-perdraw`). The pre-dark-fix copy is
  `perdraw/drive-perdraw.py.v1`.
- Logs `logs/pd-{c,r720,r,c2,xc}.log`; timelines, vm.csv and captures in `lights2/perdraw/<arm>/` and `shots/<arm>/`.
- Slot: claimed 15:52:18Z, released 16:42:46Z (lead2 took it at 16:42:53Z). No builds; nothing merged, deployed or
  pushed; the recipe was not touched.
