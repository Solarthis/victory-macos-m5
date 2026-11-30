# ML-skip repeat, 2026-11-29 14:41-15:13Z

## Verdict: KILLED
Skipping the 49 ML tensor-op programs does **not** make heavy frames faster. The earlier -142 ms does not repeat.
Resolution is about 26 ms (control vs control), so any real gain is at most about that, and none was seen.

| matched comparison (draws >=4000, 10%, +/-10 frames) | pairs | median frame delta ms | faster |
|---|---|---|---|
| m1 - c1 | 18 | +20.1 | 3/18 |
| m1 - c2 | 15 | -3.3 | 9/15 |
| m2 - c1 | 20 | +28.4 | 4/20 |
| m2 - c2 | 27 | -2.6 | 14/27 |
| skip - control, pooled | 80 | +13.3 | 30/80 |
| c2 - c1 (noise yardstick) | 23 | +25.7 | 4/23 |

Per-present heavy medians, in run order: c1 289.5, m1 314.8, c2 317.1, m2 334.4 ms (DC periods 282, 310, 317, 323).
Runs got slower over time, so order drift is mixed into every pair; neither neighbour of either skip run shows a gain beyond 3 ms.

## Runs
Order mlr-c1, mlr-m1 (skip), mlr-c2, mlr-m2 (skip). Same exe, seed, save, play7, AB=20 STAGES=1 to world+1100;
added to all four: VICTORY_CAPTURE_WORLD=450,600,750,900,1000,1080. Runner `mlrepeat/run.sh`, `series.sh`.
- All driver rc=0, no dumps, after each: no game, no slot.lock, reaper --check rc=0. Caches deleted. Disk 30 GiB free. Compile end world+0..1.5 s.
- c2: game needed SIGKILL at the driver's stop (run.sh rc=-9), after the measured range.
- Skip confirmed: direct dispatches -1020/frame, listed ML programs 592/665 per frame in controls, 0 in skips.
- Screen locked, display off, AC, no thermal warning. Quiet gate (non-Claude/T3 >50% CPU): c1 0 s, m1 10 s, c2 10 s, m2 70 s, all passed.
- During runs (30 s samples, `mlrepeat/*.during`): Claude Helper (Renderer) mean 62-84%, peaks 163%; bursts of mediaanalysisd in c2 and m2, photoanalysisd/mobileassetd/logd in m2.

## Components, heavy periods (full table `mlrepeat/parts.txt`; paired = pooled 80 pairs, noise = c2-c1)
| per frame | control | skip | paired delta | noise |
|---|---|---|---|---|
| dispatches (bindcost d-binds) | 3200-3313 | 2346-2367 | -1028 | -9 |
| dispatch record disp-prep ms | 183-195 | 167-170 | **-23** (all 4 pairs -14..-29) | +12 |
| per-dispatch bind us (average) | 54-57 | 71-73 | +15 (cheap ones removed) | +4 |
| ML programs in top list: bind ms (us each) | 15.8-19.0 (27-29) | 0 | -20 | +1 |
| draw record prep ms | 326-335 | 354-377 | +27 | +14 |
| submit total ms | 269-304 | 299-308 | +12 | +24 |
| prepare ms | 139-169 | 147-180 | +12 | +22 |
| - deferred / heap sync / uploads / evict ms | 72-81 / 21-22 / 30-38 / 12 | 83-84 / 26-27 / 33-45 / 13 | +3 / +5 / +1 / +1 | +7 / 0 / +7 / +1 |
| deferred steps: slot / refresh / gpu-write | 48-49k / 22k / 2.5k | 46-47k / 21-22k / 2.0k | -2920 / -772 / **-555** | +52 / +145 / +16 |
| fence wait ms / GPU ms | 107-108 / 107-111 | 108 / 108-109 | -0.8 / -0.4 | +3 / +0.3 |
| copy-back ms ; MB | 18.3-18.6 ; 0.9 | 19.3-19.6 ; 0.9 | +1.0 ; 0 | +0.9 ; 0 |
| submissions ; held segments | 9 (queue line 17.8) ; 212 | 9 (17.8) ; 211-214 | 0 ; 0 | 0 ; +1 |
| shader-declared writes left in copies, GB | 72-73 | 35 | **-43** | +3 |
| pages marked, not copied back | 223-243 | 230-232 | -9 | +16 |

## What the ML dispatches load
- Mostly title-side dispatch recording (CPU binding): about 1020 dispatches/frame, ~31% of all. Measured saving 23 ms of disp-prep;
  listed programs cost 27-29 us each, which extrapolates to ~28 ms for all 1020 (estimate). Mirror/table binding is the bulk of dispatch bind time.
  It did not turn into frame time: submit and fence wait did not fall.
- Submit: ~4200 fewer deferred steps (6%), including 555 gpu-write steps (22%), with no measurable ms saving. Heap sync/deferred ms differences are within or near noise.
- GPU: no measurable load (GPU ms and fence wait unchanged).
- GPU-written data: ML accounts for ~43 GB/frame of *declared* shader writes (summed declared ranges, not distinct bytes), all left in host copies.
  Copy-back is unchanged at 0.9 MB/frame, 0 title pages copied back. Distinct ML-written buffer count is not logged.
- Unexplained: `prepare ... for-write` is ~2500/frame higher with the skip (12.6k -> 14.8-15.5k), in both skip runs.

## Picture
Runtime frame dumps (`shots/mlr-*/frame-N.png`, 640x360; sheets `mlrepeat/frames.png`, `frames-pairs.png`): in the cell scene,
w+450..1080, skip frames show no visible loss against controls at matching views (face, hair, window, bunks, text, lighting).
Camera paths differ between runs after w+600, so this is by eye, not a pixel diff. Not checked: other scenes, full resolution, motion artefacts.
