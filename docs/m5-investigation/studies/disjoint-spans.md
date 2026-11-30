# VICTORY_DISJOINT_SPANS (dspans lane, 2026-11-29)
Worktree `src/VIctory-macOS-dspans`, branch `perf-disjoint-spans` from main 2a7f789d. Upstream 6d4e60b7 (#675), c52c59aa (#701), wants 694d65d2 (#613).

## Progress
- worktree created.
- stage 1 code (counters only, diagnostics + VICTORY_DRAWCOST=1): `bindless::size_spans` at each `Step::Heap` (before `refresh`): per dirty hull
  (once per copy+kind until the batch flushes that copy) the same views' disjoint spans (ranges::coalesce_intervals, 256 KiB gap, 16 cap,
  as upstream), bytes and changed-page bytes (`Shadow::changed_bytes`, untracked parts whole) in hull vs spans; refresh batch copy us/bytes.
  Per-frame line "disjoint spans this frame" (queue::account_frame). gap_changed = upper bound of what disjoint spans skip (slot/table
  refreshes may copy those pages anyway).
- s1 build (2a7f789d + working tree): native drawcost 11/11, ranges+bindless+hold 25/25; Wine victory-gpu off and on (DRAWCOST=1) 609 passed,
  1 failed (known list:: one), 23 ignored; nodiag check pass (8 warnings: +3 for the then-unused span helpers); pinned lights2/dspans/victory.exe
  sha256 2644f0cfbe4eeb5e.
- c1 boot (2644f0cf, story A seed-data, play7, seed lights2/perdraw/seed, 600 s, AC 61%, 60 GiB free): driver stop at world+2200 (frame 4965),
  crash=None, 0 dumps, 0 ERROR/panic/device-loss lines, peak GPU 11.09 / wired 12.78 GiB; slot.lock released, no game, reaper --check rc 0; cache deleted.

## Stage 1 result (c1.size-4000.txt; 11 periods >= 4000 draws, median 4615 draws, 283 ms/frame)
| per frame, median | today's hulls | disjoint spans (256 KiB gap, 16 cap) |
|---|---:|---:|
| dirty hulls / spans added | 3203 | 3214 (only ~10 copies/frame have a hole > 256 KiB) |
| bytes covered | 2.78 GB | 2.78 GB (-0.14%) |
| bytes on changed pages (what a take copies) | 86.5 MB | 86.3 MB |
| gap (skippable upper bound) | | **0.23 MB = 0.3%** |
Refresh-batch copy rate 0.675 us/KB -> skippable **~0.17 ms/frame (mean 0.15, max 0.36)**, far under the 5 ms gate. (>= 3000 draws: same, 0.15 ms.)
The skip is an upper bound (slot/table refreshes may copy those pages anyway). The sizing walk itself cost ~72 ms/frame, which inflated this run's
heaps step (85 ms vs 33.6 baseline), but the gate uses byte ratios, so that inflation does not change the verdict.

## Verdict: STOP at stage 1 (kill criterion met). No port built or measured, switch never shipped, nothing committed or deployed.
The ~5 GB of hulls are not min-to-max spans across holes. The views cover each dirty copy nearly densely, so the heaps-step/refresh-batch time is
the changed pages themselves (~86 MB/frame) plus per-copy work across ~3200 dirty copies, not gap bytes.
Worktree `src/VIctory-macOS-dspans` (branch perf-disjoint-spans at 2a7f789d) holds UNCOMMITTED: s1 counters plus an unbuilt, untested draft of the
port (per-stripe span cache, refresh_disjoint, 2 tests). Saved as s1-counters-plus-unbuilt-port.patch. Do not use the draft without stage 2/3.

## Next increment (if pursued)
The targets are the ~86 MB/frame of changed pages and the per-dirty-copy cost (3200 hulls/frame), not holes. Size first: the time split of
`take_split` vs copy vs re-protect per refresh batch (copystat already has watch/protect ms), and how many of the 3200 dirty copies change
per list vs per frame (dirty-bit churn). CENSUS_FAST (qsync.md) remains the other small candidate.
Files: dspans.md, size.py, run-dspans.sh, guard.sh, ../drive-dspans.py, s1-*.log, c1.size-{3000,4000}.txt, ../../logs/dspans-c1.log, ../dspans-c1/.
