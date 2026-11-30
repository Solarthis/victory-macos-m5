# Upstream heap-sync switches port (2026-11-29, qsync lane)

## Verdict: STOPPED before porting (size limit). No KEEP/KILL: nothing built, run or measured.
Local main 2a7f789d unchanged; no worktree, branch, commit, deploy or slot use.

## Upstream
- VICTORY_CENSUS_FAST: 7337fe52 (#529). VICTORY_DISJOINT_SPANS: 6d4e60b7 (#675), fix c52c59aa (#701).
  VICTORY_QUICK_SYNC: 75fa4b88 (#689). Measured together only (95e70893): M5 Pro -5.4%, heap sync 38.5->33, list steps 35.5->28.5 ms.
- None of 7337fe52, 6d4e60b7, c52c59aa, 75fa4b88, nor the earlier 876b400c (#439), 8c9f2918 (#568), 694d65d2 (#613) is in main.

## Per switch
| switch | local equivalent | portable | upstream non-test lines (+, approx.) |
|---|---|---|---:|
| QUICK_SYNC views | none | not alone: needs #439's batched heap sync (mirror_synced_batch, views_at_batch, StagingHeap, Viewed::set_batch); local sync_slots_bytes calls mirror() per stale slot | ~510 + #439 ~916 |
| QUICK_SYNC maps | none | yes, by hand (fold hasher + hash range table); in-run ab needs maps rebuilt on a stage flip | ~450 |
| DISJOINT_SPANS | none (SPANS_QUICK skips a lock; VIEWED_STRIPES stripes it and still merges one min..max hull per copy) | yes, but rewrite against stripes; also wants #613 hull generation + #701 | ~700 (+~345 tests) |
| CENSUS_FAST | none (uav_stripes mask only skips stripes with no UAV hull; widened_writes_into still walks every range of the others) | yes | ~260 (466 with tests) |
FAST_DESCRIPTOR_SYNC (page diff), NARROW_DESCRIPTOR_SYNC and HEAP_SYNC_BEHIND (timing) do none of the three.
Line counts: diff lines ahead of each file's test module; new files cut at `mod tests`.
Total portable well over the ~300 limit (about 1400 without the views part, about 2800 with it and #439).

## What the local logs say (logs/pump-3.log, pinned pump exe, drawcost on)
- Waited for the behind heap-sync round: 3.3 ms/frame (mean of 180 reports). Heap sync mostly runs off the submitting thread here
  (SYNC_FINE + BEHIND), so upstream's heap-sync saving is unlikely to carry over in full (inference).
- Preparing, last 40 reports, medians: list step "heaps" 33.6 ms, refresh batches 20.3 ms. This is what DISJOINT_SPANS targets,
  but hulls (4.9-5.1 GB) already cover nearly all of the host copies (~5.2 GB); how much of that is dirty pages in holes is not measured.
- Heap-writing draws, reports with >1000 draws: 11-12/frame (nonzero in ~2/3), ~175k ranges. CENSUS_FAST's cost today is not
  timed by any local counter.

## Option if a narrower job is wanted
CENSUS_FAST only, hand-ported smaller than upstream: a UAV-only BTreeMap per Viewed stripe, read by widened_writes_into while the
ab stage is on (no snapshot cache); estimate ~60-80 lines + test. Its gain may well be under the 5 ms bar (not measured), so time
sync_widened first. DISJOINT_SPANS is the larger candidate and needs its own budget.
