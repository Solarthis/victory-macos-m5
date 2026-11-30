# VICTORY_EARLY_SUBMIT (early lane, 2026-11-29)
Worktree `src/VIctory-macOS-early`, branch `perf-early-submit` from main 2a7f789d. Design: ../early-submit-design.md.

## Progress
- worktree created.
- step 1 code: EarlyReject + HostList::early_plan (read-only), Shadow::busy, shadow::copied_at, per-frame 'early plans this frame' line (DRAWCOST).
- c1 boot (s1 exe 3545c278, 600 s, recipe, battery 67%, lowpower 0): rc 0, 0 dumps, peak GPU 11.3 / wired 13.2 GiB, slot released, reaper 0.
  Frames >= 3100 (598): new blocked heads sent/held/unknown 3.40/9.54/0.69 per frame; first-version plan: **0 eligible**.
  Rejects/frame: written-copied 3.40, after-work 2.96, host 1.97, refresh-busy 1.18, texture 1.05, copy 0.06.
  Both top reasons were cruder than needed: after-work is mostly list.rs `leave` (keeps objects alive, writes nothing); written-copied
  rejected any write into a copied region. Refined: `defer_keep`, written words checked against ranges the list reads; Budget host
  step split out (own words). Also added (missed in the design) marked-writes / marked-in-flight: finish takes the ONE global mark
  bitmap, and marked heap-UAV writes are not in `pending`.
- s1b build (commit 8e35044d): native drawcost 11/11, hold+pump+early 17/17; Wine victory-gpu off and on (DRAWCOST=1) 609 passed,
  1 failed (known list:: one), 23 ignored; nodiag check pass; pinned lights2/early/victory.exe sha256 07df1557f6a931d4.
- c2 boot (07df1557, 600 s, recipe, battery ~60%): driver stop at world+2632, run.sh rc 1 after the driver's kill (no panic/ERROR/device
  loss line, 0 dumps; same shutdown pattern as pump-3), peak GPU 10.8 / wired 12.6 GiB, slot released, reaper 0, cache deleted.
  World+700 on (1937 frames): new blocked heads sent/held/unknown 3.16/9.66/0.34 per frame; **eligible 0.00/frame**
  (frames >= 5000: 3.67 sent, still 0 eligible). Rejects/frame: marked-in-flight 3.16 (every one), marked-writes 1.19, texture 1.01,
  after-work 0.99, refresh-busy 0.27, copy 0.01. The refinements worked (written-copied 3.40 -> 0, host 1.97 -> 0).
  Sole reason: marked-in-flight 0.98/frame; no other head has a single reason.

## Verdict: STOP at step 1 (kill criterion met). Mechanism not built, nothing deployed, switch never existed in behaviour.
>= 1.5 eligible early sends/frame is not reachable with safe first-version rejections. Upper bound if the whole
"marked-in-flight" class were removed: 0.98/frame, before the mechanism-time rejections (split marks, groups, races).
The blocker is structural and was not in the design: page write marks go into ONE global bitmap per kind
(`shadow::copy_back_marks`). N's finish takes every mark set so far, so a following submission whose shaders mark pages would
lose its marks to N, with N copying back half-written pages. N's marked heap-UAV writes are also not declared in `pending`,
so an early refresh of those pages could take title bytes over the GPU's bytes before N compares them.
Every sent writer seen marks pages.

## Next increment (if pursued)
Per-submission mark bitmaps: two alternating bitmaps chosen at prepare and bound through the same root/heap slot the shaders read
(victory_shader::emit "Write marks"), with N's copy_back_marks reading only N's bitmap; plus N's marked hulls recorded at hand-over
as a per-submission written-range set (the zero-copy §5 fallback), checked against N+1's dirty refresh ranges.
Re-run c2 with those counters. Kill again if eligible < 1.5/frame. Then texture uploads (1.0/frame) and texture read-backs/after-work (1.0/frame) are the next reject classes.
Files: early.md, plans.py (analyser), run-early.sh, guard.sh, ../drive-early.py, s1*/c1/c2 logs, ../../logs/early-c{1,2}.log.
