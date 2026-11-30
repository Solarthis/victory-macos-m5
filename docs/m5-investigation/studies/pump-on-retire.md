# VICTORY_PUMP_ON_RETIRE (2026-11-29, pump lane)

## Verdict: KEEP, marginal (default off, not deployed)
Meets the bar (>= 5 ms paired gain at 4000+ draws, clean tests, unchanged picture): paired median -8.4 ms.
The evidence is weak: one run, means are smaller, and one pairing direction shows nothing. Repeat before putting it in the play recipe.

## Change
Branch `perf-pump-on-retire`, commit 86182ce1 (from f82360fb), worktree `src/VIctory-macOS-pump`.
- `VICTORY_PUMP_ON_RETIRE` (`1` / `abK`, off): `retired_one` -> `queue::pump_retired`; pumps (same `pump_held_if_free(Why::Fence)`, same place)
  after every retired submission's bottom-of-pipe writes, not only when a fence move ran.
- VICTORY_DRAWCOST=1: per-frame line "held writers this frame": `new` (heads newly found blocked) and `at_present`, each sent/held/unknown;
  `retire_overlaps` (retire thread began a submission while one it had sent was unretired). The release-cause line is unchanged.
  "sent" = handed to the host (from just before prepare) and writes not yet made. A head with several unmet waits takes the worst.
- Tests: `pump_on_retire_switch_and_trigger`, `a_blocked_head_names_where_its_writer_is`.

## Tests / build (`times.txt`, b1)
Native drawcost 11/11, hold+pump 17/17. Wine victory-gpu off and on (DRAWCOST=1, PUMP=1): 608 passed, 1 failed (known list:: one), 23 ignored.
Nodiag check pass (5 warnings). Release exe pinned `lights2/pump/victory.exe` sha256 67f6c5b8f7f3105b.

## Run pump-1
Story A save, play7, seed lights2/perdraw/seed, AB=20 STAGES=2, switch ab1, 1020 s, AC, lowpowermode 0, no quiet gate, screen locked.
run.sh rc=0, stopped by driver at world+3494, 0 dumps, no valve releases, peak GPU 11.59 GiB; no game, no slot.lock, reaper --check rc=0.
Compile end world+6 s. 324 periods, 59 at >= 4000 draws (30 off, 29 on).

| on - off, heavy periods | pairs | median ms | mean ms | faster |
|---|---:|---:|---:|---:|
| both neighbours pooled | 46 | **-8.4** | -5.1 | 27/46 |
| same, draws within 10% | 37 | -10.4 | -9.0 | 25/37 |
| same, draw-adjusted (46.8 us/draw) | 46 | -12.9 | -11.4 | 31/46 |
| vs off period before | 22 | -18.5 | -20.8 | 17/22 |
| vs off period after | 24 | +3.4 | +9.3 | 10/24 |
| triplets (drift cancelled), raw | 36 | -9.7 [95% -14.8, +0.2] | +0.3 | 23/36 |
| triplets, draw-adjusted | 36 | -13.7 [95% -19.0, -6.7] | -8.3 | 27/36 |

Per-present heavy median: off 294.7 (n=567), on 287.5 (n=545). Stage medians: 290.5 -> 281.1 ms; prepare 139 -> 128; fence wait 111 -> 109;
retire wait 13 -> 20 (paired +6); ahead-signals 11.2 -> 3.8/frame. The last two fit pumped work now running on the retire thread (inference).

| per frame, heavy periods (mean) | off | on |
|---|---:|---:|
| released by timer | 7.87 | 3.83 (46/46 pairs lower) |
| released by fence/retire pump | 5.55 | 9.53 |
| released by submission / signal / wait / present | 0.20 / 0.04 / 0 / 0.06 | 0.14 / 0 / 0 / 0.07 |
| segments waited | 13.7 | 13.6 |
| new blocked heads: writer sent / held / unknown | 3.75 / 8.78 / 0.90 | 3.76 / 8.90 / 0.61 |
| at present: sent / held / unknown | 0.79 / 3.21 / 0 | 1.37 / 2.78 / 0 |
| retire overlaps (all frames of the run) | 0 | 0 |
| flicker null reads, mean (median) | 22.4 (5.5) | 18.1 (3.0); paired median +0.3 |

For early-submit-design.md C1: writer in flight ~3.0 median / 3.8 mean per frame (above the "< 2" kill line); most blocked heads' writers are still held.

## Picture
Runtime frame dumps `shots/pump-1/frame-*.png`, sheet `lights2/pump/frames.png` (off/on pairs 20 frames apart, w+450..2220): no difference attributable
to the switch. Line streaks on the cell wall at w+1600/1620 appear in both stages (also seen on main in coverage.md). The 3 "black frame" warnings are at
load/intro frames, as in main's logs. Not checked: motion artefacts, full resolution.

## Note
`Host::settle` never waits on the retire thread, so a second submission in one retire-thread pump would overlap the first. Existing fence-move pumps have the
same path; this switch uses it more often. `retire_overlaps` stayed 0. Keep watching it in any repeat.

Files: pump-1.analysis-4000.txt, pump-1.triplets.txt, pump-ab.py, triplet.py, run-pump.sh, ../drive-pump.py, ../pump-1/, ../../logs/pump-1.log.

## Repeats (2026-11-29, pump-2 and pump-3)
Verdict: **KEEP** (pooled rule met; still marginal and run-dependent; nothing deployed).
Same pinned exe (sha256 67f6c5b8f7f3105b), seed, save, route, `PUMP_SECONDS=1020`, AB=20 STAGES=2 ab1; `logs/pump-N.env` matches pump-1 apart from the run name.
Both: 30 GiB free, background CPU quiet at once, AC. Analysis: pump-ab.py / triplet.py `--min-draws 4000`; pooling: pool.py (pairs and triplets formed inside each run).

| on - off, >= 4000 draws | heavy periods | pairs median / mean ms | faster | triplets median [95%] ms | draw-adj. triplets |
|---|---:|---:|---:|---|---|
| pump-1 | 59 | -8.4 / -5.1 | 27/46 | -9.7 [-14.8, +0.2] | -13.7 [-19.0, -6.7] |
| pump-2 | 78 | -5.7 / -12.1 | 39/70 | -2.3 [-10.8, +1.9] | -3.3 [-8.2, +2.0] |
| pump-3 | 58 | -23.3 / -25.6 | 32/46 | -19.6 [-31.9, -4.2] | -22.1 [-33.2, -12.3] |
| **pooled** | 195 | **-9.3 / -14.0** | 98/162 | **-7.0 [-12.2, -2.5]** (n=134, 88 faster) | -12.0 [-16.0, -6.6] (94/134) |

- Timer releases per frame (paired periods, mean): off 8.10, on 3.92 (162/162 pairs lower). Fence/retire releases: 5.47 -> 9.53.
- `retire_overlaps`: 0 on every frame line of all three runs.
- Flicker null reads per frame (paired periods): off mean 25.6 / median 6.1, on 16.6 / 3.3; paired median -0.5 (90/162 lower).
- Exits: all stopped by the driver at 1020 s (world+3494 / +3199 / +3596), crash=None, 0 dumps, 0 ERROR lines, no valve releases. run.sh rc 0 / 0 / **1**.
  pump-3's rc=1 came after the driver's `wineserver -k`; its log has no panic, device-loss or exception line. Counted as a shutdown exit, not a crash (inference; other driver-stopped runs here have also returned 1).
- After each run: no game, slot.lock gone, gpu-reaper --check rc=0; cache dirs deleted.
- Limits: pump-2 alone does not show the gain; neighbouring triplets share periods, so the bootstrap interval is likely too narrow.

Files: pump-{2,3}.analysis-4000.txt, pump-{2,3}.triplets.txt, pooled-3runs.txt, pool.py.

## Deployment (2026-11-29 ~16:45Z)
- `main` fast-forwarded to 86182ce1, then `2a7f789d` adds `VICTORY_PUMP_ON_RETIRE=1` to `tools/macos/play-recipe.sh` (run.sh sources it from main). Supersedes "not deployed" above.
- Build from main (CARGO_TARGET_DIR `targets/binds`, recloned from main's `target`), release `--features diagnostics`; nodiag check pass (5 warnings). Wine suites not rerun: only the recipe differs from 86182ce1.
- Installed `~/Leonida/victory.exe` sha256 `afcdfa0ef27f17e459a4636676b21d9b08b4507a47d20713554ab7be2d9e2ce9` (copy: `victory-deploy.exe`). Preflight before 66/66, staged 67/67, installed 67/67.
- Smoke `pump-deploy-smoke` (installed exe, normal recipe, driver's usual log-only DRAWCOST/FLICKER, seed lights2/perdraw/seed, copied save): world+300 (frame 3427) in 480 s, run.sh rc 0, switch logged `asked=On`, retire_overlaps 0, 0 ERROR/panic/device-loss lines, 0 dumps, slot released, reaper --check rc 0. Cache deleted.
- Picture: dumps frame-512/1024/2048 and window captures are sane; frames.png starts at w+450 so world captures were compared with cov-story2/cov-ctl2 (old build): same cutscene, same dissolve streaks. 4 black-frame warnings (frames 1, 7, 1161, 1167), same load/intro pattern as earlier runs.
- Rollback: copy `lights2/pump/victory-pre-pump.exe` (sha256 b03cdc02…) to `~/Leonida/victory.exe` AND `git revert 2a7f789d` (else the preflight fails on the old exe).
- Pushed `main` to `privbackup`.
