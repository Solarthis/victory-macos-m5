# Refresh batch split (refsplit lane, 2026-11-29)
Branch `perf-refresh-split` @ ee1adfe0 (from main 2a7f789d, local only), worktree `src/VIctory-macOS-refsplit`. Counters only, diagnostics + VICTORY_DRAWCOST=1.
Exe `lights2/refsplit/victory.exe` sha256 5e4263fc44afb6d89a62eb5dd7ed51c4692c4af3813dc43458a850797df5de90.
Boot `refsplit2`: play7, seed perdraw/seed, data 5k6/seed-data, recipe + DRAWCOST=1, AB=20, STAGES=1, 1100 s, AC 64%, 56 GiB free, no screen-lock flag in ioreg.
Exit: driver stop at world+5039, run.sh rc=0, crash none, 0 dumps, 0 ERROR/panic/DEVICE lines, slot released, reaper ok, run cache + save copy deleted.
(First boot `refsplit` was cut at world+720 by a T3 server restart; stale lock removed; artefacts in `run1/`, not used.)
**n = 98 periods** of 20 frames, >=4000 draws, after COMPILE END. Per frame: median 242 ms, 4630 draws. MB = 1e6 B.

## 1. Refresh batch time (unhashed frames, median ms/frame)
Wall 21.5 ms (existing "refresh batches" counter 23.6). Flushes spread over 4 threads (WIDE_REFRESH), so parts are thread-ms; wall share = 21.5 x share.
| part | thread-ms | share | ~wall ms |
|---|---:|---:|---:|
| (a) finding changed pages (take_split less guard) | 5.0 | 8% | 1.6 |
| (b) copying bytes | 6.4 | 10% | 2.1 |
| (c) guard step: lock, alias guard, re-protect, clear changed marks | **44.8** | **69%** | **14.8** |
| ... of which protection calls | 8.4 | 13% | 2.8 |
| (d) copy notes (saved bytes, widened, snapshot) 2.9 + rest of update 6.0 | 8.8 | 13% | 2.9 |
| total thread time (own diag 3.8 thread-ms excluded) | 64.9 | 100% | 21.5 |
Inside (c), from the existing copystat (all threads and callers, so upper bounds): guard-lock wait 25.6, other-mapping work 6.6, protect 16.2 ms/frame.
Hashed frames give the same split (c 45.0, wall 22.8).

## 2. Repetition (per frame, mean unless noted)
| item | count / MB |
|---|---:|
| range updates asked / that copied bytes (median) | 3311 / 3160 (mean 2938) |
| distinct buffers / distinct exact ranges copied | 2273 / 2329 |
| buffers / ranges copied more than once in the frame | 294 / 295 |
| repeat updates of an exact range: all / within one list / within one submission | ~609 / 0.2 / 45 |
| flushes / lists incl. final flush / submissions | 39 / 16 / 9 |
| bytes copied | 60.6 MB (whole pages 42.8, part pages 17.8, untracked 0) |
| bytes of updates whose exact range was already copied this frame | 23.9 MB |
| same bytes of the same copy again: in frame / in submission / in list | **15.8** / 2.7 / 0.3 MB |
| same title addresses again, across copy objects too | 23.3 MB |
Byte identity (odd 20-frame blocks; full 64-bit hash of every byte of each <=64 KiB page segment, vs its last copy in that block):
| MB/frame | identical | changed | first seen in block |
|---|---:|---:|---:|
| whole pages | 16.8 | 12.1 | 14.4 |
| part pages | 9.3 | 3.5 | 5.0 |
| total (identical = 63% of comparable) | 26.1 | 15.6 | 19.4 |
| of which repeats within the frame and identical | 10.3 | | |

## 3. Size histogram (mean per frame)
| size | contiguous copies: count | MB | range updates: count | MB |
|---|---:|---:|---:|---:|
| <=4 KiB | 2126 | 2.0 | 2125 | 2.0 |
| <=64 KiB | 867 | 28.2 | 756 | 21.2 |
| <=1 MiB | 110 | 24.6 | 49 | 15.6 |
| >1 MiB | 3 | 5.8 | 9 | 21.9 |

## Verdict
**No safe >=15 ms target.** The whole batch is only ~21.5 ms wall. Dedup is not it: copying is ~2 ms wall, so dropping all 15.8 MB of repeats saves about 0.5 ms of copy (identical bytes, 26 MB, under 1 ms, and detecting them costs more than copying); repeats within a list are ~0.
The cost is (c), ~15 ms wall: ~3,000 small updates each take the guard lock and protect on their own, on 4 threads that wait on each other. Protection calls are only ~2.8 ms of it, so most is lock wait/bookkeeping.
**Smallest change:** guard per flush, not per range: collect the changed pages of all the flush's ranges, take the guard once (one stripe lock set, aliases once, protect coalesced runs), clear the marks, then spread only the copies over the threads (guard-before-copy order kept).
Expected 5-10 ms/frame (upper bound ~12 wall ms; estimate, not measured). Gate it on an A/B: (c) thread-ms must fall by more than half and frame time with it.
Caveats: wall shares assume thread-time shares carry to wall; timers add some overhead to the small parts; one boot.
Files: split.py, copystat.py, refsplit2.split.txt, refsplit2.copystat.txt, build.log, ../refsplit2/, ../../logs/refsplit2.log.
