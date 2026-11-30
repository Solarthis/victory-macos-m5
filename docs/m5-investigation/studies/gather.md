# Hoisted clamps as gather passes (`VICTORY_CLAMP_GATHER`) (gather lane, 2026-11-28)

Branch `gather` at `04782f3c`, one commit on main `d3397623`. The worktree is `mactrack2/src/VIctory-macOS-gather`
(locked). The switch is **off by default**. The pinned exe is `lights2/gather/victory.exe`, a diagnostics release of
`04782f3c`, sha256 `b8c8e05f6cd6…527d`. Its file name stays `victory.exe`, which keeps the Metal cache warm.

Nothing was merged, pushed or deployed. `~/Leonida/victory.exe` was not touched.

## Bottom line

**The gather pass works and costs nothing, but it is not a frame-time lever.** It turns about 1,020 one-group
dispatches a frame, each with its own UAV barrier, into about 35. The frame moves within noise, and the fence wait
drops by roughly 1.5–3.5 ms.

- **Why ~1,000 clamps dispatched alone.** None of the three suspected reasons applies.
  - Windows never see a hoisted clamp: `draw.rs` gives a call a window only when it is *not* hoisted.
  - The write generation does not apply either, because the hoist rule already keeps out any record written
    earlier in the list.
  - The only boundary is the prelude itself, one per host list.
  - Every hoisted clamp was simply its own `Dispatch(1,1,1)` plus a barrier in `indirect::record_batch`.
- **What the census found** (control stage, periods of 4,000+ draws, medians per frame):
  - 1,056 hoisted clamps in only **35 preludes**, about 30 each.
  - 1.1 source buffers per prelude.
  - 95 % of the calls have the same buffer, kind and stride as the call before them in their prelude.
- **Gather stage:** dispatches drop from 1,058 to **34.5 a frame (−96.7 %, lower in all 11 pairs)**, one per prelude,
  with no call left alone. The time spent recording preludes stays at 0.7 ms a frame.
- **GPU effect:** about 1.5–3.5 ms a frame of fence wait.

  | Measure | Result |
  |---|---|
  | Paired median, 3,000+ draws | −3.4 ms; 90 % bootstrap interval of the median −3.9..−1.2; lower in 12 of 17 pairs |
  | Paired median, 4,000+ draws | −3.6 ms; lower in 8 of 11 pairs |
  | Regression over 36 periods | 1.3 µs per removed dispatch, about 1.4 ms a frame |

  The Metal trace (two periods per stage, so only indicative) shows GPU busy 65.2 → 63.7 ms a frame and the compute
  channel 45.7 → 42.9 ms. The encoder count is unchanged at 355 a frame. D3DMetal kept each prelude's dispatches in one
  compute encoder, so the barriers were never encoder splits.
- **Frame time: no measurable change.**
  - 4,000+ draws: −8.0 ms paired median, lower in 7 of 11 pairs, mean −20.3.
  - 3,000+ draws: −14.6 ms, lower in 11 of 17 pairs, 90 % interval of the median −57.9..+16.1.
  - The paired t is about −1 in both cuts.
  - The submission-prepare swings have no mechanism, since gather adds no CPU work. They are scene noise.
- **This was never a CPU lever.** Hoisted clamps cost the title threads nothing: they are recorded at submission, at
  0.7 ms a frame either way. Their cost is GPU timeline only, which matches the micro-bench's ~2.4 µs per hoisted clamp.
- **Picture and health:**
  - The clamped arguments are word-for-word what single clamps write (tests).
  - Dropped draws were 19 in both stages, with no budget lines.
  - A stage-0 capture (`t00334`) and a stage-1 capture (`t00339`), 5 s apart, show the same fully drawn cell.
  - No crash, device loss or dump.
- **Recommendation.** It is safe to merge. It is a harmless recipe candidate (`VICTORY_CLAMP_GATHER=1`) for a few ms
  of GPU time, but do not expect frame time from it.
- **What remains of the ~1,880 one-group clamp dispatches a frame** (from the dispatch census):
  - about 800 inline clamps of indirect dispatches, which windows exclude (`kind == DISPATCH`);
  - 98 window passes;
  - 35 gather passes.

  At the measured ~1–3 µs of GPU each, windows for dispatches would be worth at most ~1–2.5 ms.

## 1. The census (step 1)

The drawcost line now ends with a ` | gather:` section, which is always printed. Each field is named once, so the lanes'
unanchored readers still work. A test pins this.

```
| gather: prelude-lists 35.0 prelude-clamps 1057.8 prelude-dispatches 1057.8 source-buffers 38.0 gather-passes 0.0
  gather-rows 0.0 gather-alone 0.0; after-last: first-call 35.0 same-key 1008.4 new-source 4.2 new-kind 3.2
  multi-call 0.0; window-miss: miss-dispatch 804.5 miss-multi 0.0 miss-off 0.0 miss-shape 0.0; window-open:
  open-fresh 33.0 open-key 42.5 open-generation 25.1 open-full 3.0
```

(Control-stage medians of `ga-ab-1` at 4,000+ draws. All values are per frame.)

| Hoisted clamps, per frame (4,000+ draws) | Control | Gather |
|---|---:|---:|
| Preludes with clamps | 35.0 | 34.5 |
| Clamps in them | 1,057.8 | 967.9 |
| **Clamp dispatches in preludes** | **1,057.8** | **34.5** |
| Gather passes / rows / calls kept alone | – | 34.5 / 967.9 / 0 |
| Source buffers (summed over preludes) | 38.0 | 37.5 |
| vs the call before, in its prelude: first of the prelude | 35.0 | 34.5 |
| … same buffer, kind and stride | 1,008.4 | 923.9 |
| … another source buffer / another kind or stride | 4.2 / 3.2 | 3.4 / 3.0 |
| … more than one record or a count buffer | 0 | 0 |
| Prelude recording, ms (`preludes` in submit) | 0.7 | 0.7 |

| Inline clamps, per frame (4,000+ draws, control) | Count |
|---|---:|
| Inline in all / taken by windows (98 windows) | 4,009 / 3,217 |
| No window: indirect dispatch (`kind == DISPATCH` is excluded) | 804.5 |
| No window: more than one record or a count buffer / windows off / record shape | 0 / 0 / 0 |
| Window opened: none open (first in its list, or after a single clamp) | 33.0 |
| Window opened: another buffer, kind or stride | 42.5 |
| Window opened: a GPU write noted since it opened (write generation) | 25.1 |
| Window opened: full (256 records) | 3.0 |

- **"Window off":** hoisted calls never reach `windowed` (`hoist || early || … => None` in `State::execute_indirect`).
  Inline single records always have windows here, because the recipe sets `VICTORY_CLAMP_WINDOW=1`.
- **"Generation changed":** this only splits windows (25 a frame). A hoisted record is by construction one that nothing
  earlier in its list wrote (`WriteHazard::can_hoist`).
- **"Prelude list boundary":** 35 a frame. This is the floor for one pass per prelude, and gather reaches it.

## 2. The change (`04782f3c`, +1,138/−97 in 6 files)

- **`indirect-clamp.hlsl`: a `gather` entry with its own root signature.** It has the clamp's constants, the budget and
  destination views, the table at t1 and eight source views (t0, t2–t8).
  - One group walks the table in tiles of 64. Each lane clamps one row with the same bounds and the same words read and
    written as `clamped`.
  - Lane 0 then charges the tile's rows in order, with or without `rest`, exactly like the clamp.
  - A row is four words:
    1. kind, source, count source and the record's index in its call;
    2. the byte offset in its source;
    3. the byte offset of the clamped form in the destination;
    4. the byte offset of the count word.
  - Rows past their call's count are neither clamped nor charged.
  - **The existing `main` clamp's DXIL is byte-identical** (`cmp` against main's build).
- **`build.rs`:** DXC compiles both entries (`indirect-clamp.dxil` and `indirect-gather.dxil`), and both are signed at
  load.
- **`indirect.rs`:**
  - `clamp_gather_enabled()` reads `VICTORY_CLAMP_GATHER` as `1` or `abK`, and logs one start-up line.
  - `gather_pipeline()` uses the precompiled form, else FXC. With neither, hoisted clamps keep the batch.
  - `plan_gather()` builds the rows and steps in call order. A pass splits only at a ninth source buffer or another
    destination chunk. A call of more than 64 records keeps its own dispatch, recorded between passes so the budget
    order holds.
  - `record_batch()` records the passes, with a UAV barrier only between passes.
  - `PendingClamp` now carries the source, destination and count buffers' base addresses (`enqueue_in`).
- **`host.rs`:**
  - The prelude plans the table before it takes the states lock. The gather PSO is made at the first `enqueue_in`, with
    no lock held.
  - The table goes to the list's scratch and is kept in `HoistedClamps` until reset, so a re-submitted list runs the
    same table.
  - `enqueue_hoisted_clamp` hands out the chunk base.
- **`draw.rs`:** passes `(args_gpu − offset, offset)` and the count's base and offset, and counts why an inline clamp has
  no window.
- **`drawcost.rs`:** the 20 new counters and the section.

## 3. Ordering and safety

- **What may run in the prelude.** Only calls that hoisted go into the table, so the existing hoist rule still decides
  this.
  - That rule refuses a call if anything recorded earlier in the list wrote, or may have written, its records or its
    count word, or if an inline clamp was recorded.
  - This is stricter than a window's unchanged write generation, so the generation rule is not needed in the prelude.
- **The pass runs before the list.** It reads what each call's own clamp read there, and it writes the arguments before
  any `ExecuteIndirect` in the list reads them.
  - The post-batch barrier moves the hoisted buffers to `INDIRECT_ARGUMENT`.
  - Close moves them back to `COMMON`, as before.
- **The budget is charged row by row, in call order.** Calls that keep their own dispatch run between passes, with a
  UAV barrier between every two dispatches. The list's budget words therefore come out the same.
  - A test checks the spent amount, the records refused and the largest cost, against single clamps and against inline
    clamps.
- **Sources.** Each source is read only through a view of its own buffer, the resource the window code also uses as its
  base. Offsets that do not fit a row send the call back to its own dispatch.

## 4. Tests

All runs used the worktree at `04782f3c`, the target dir `mactrack2/targets/gather` (an APFS clone of
`targets/dispatch`) and the Wine prefix `lights2/gather/wineprefix-test`. The prebuild ran outside the slot with no
game running, guard armed; the runner then re-ran everything under `slot.lock`. The two runs gave the same results.

| Check | Result |
|---|---|
| Native `drawcost` | ok, 6 passed |
| Focused Wine run (`indirect::`, `drawcost::`, `draw::`) | ok, 64 passed, 3 ignored |
| Full `victory-gpu`, switches off | 593 passed, 1 failed, 23 ignored: the known `list::tests::unordered_access_clears_have_the_same_slots_in_both_layouts` |
| Same, `VICTORY_DRAWCOST=1 VICTORY_CLAMP_GATHER=1` for every test | 593 passed, the same 1 known failure |
| nodiag `cargo check -p victory` | pass; the 4 warnings already on main |
| Release (diagnostics) | `b8c8e05f…`: precompiled clamp, precompiled gather form, the section and the switch, all in the binary |
| Recipe self-check with this exe | PASS (61 of 61) |

- **The count.** 593 is the exact lane's 588 reference (583 + 5), plus the dispatch lane's 2 tests now on main, plus the
  3 new tests below. I diffed the name lists: nothing is missing.
- **The new tests:**
  - `plan_gather_keeps_the_calls_order_and_splits_only_where_it_must`: rows, sources, the ninth-source split, a long
    call between passes, another destination, and a count word in its own buffer or the records' buffer.
  - `a_gather_pass_clamps_a_prelude_as_its_single_clamps_do`: 90 calls on 10 sources, every kind, three counted calls
    (one with a count of 0), one 100-record call, and the budget spent part way. It checks every word and the budget
    words against single clamps, with and without `rest`, and the plan shape (4 steps, the long call alone).
  - `drawcost::tests::the_gather_section_names_its_fields_once`.
- **Existing clamp tests extended with gather arms:**
  - `a_window_clamps_as_single_clamps_do` now also runs the same 24 records hoisted, as a batch and as one gather pass:
    the same words, one pass, one source.
  - `hoisted_batch_matches_inline_across_kinds_counts_and_budget` checks gather against batch against inline, budget
    words included.
  - `hoisted_argument_buffers_transition_resubmit_and_reset_cleanly`, `hoisted_indirect_execution_and_same_list_write_hazard`
    and `hoisted_prefix_and_inline_suffix_share_budget_in_order` run in both modes.
- **Positive evidence that the GPU ran these tests.** This answers `gather-review.md`.
  - Under Wine, the gather tests now fail when there is no host GPU (`wine_host`), so they cannot pass by returning
    early.
  - On DXC builds they also fail when the gather form is missing, and their plan assertions are unconditional.
  - In game, the log has `argument clamp: using the precompiled gather form`, and the stage-1 periods count gather
    passes.

## 5. The boot `ga-ab-1`

- **Setup:**
  - 15:42:16–15:52:18Z, as one slot hold with the build (`run-gather.sh both`).
  - Play7 route, 600 s, the full recipe with self-check 61/61.
  - Within-boot A/B: `VICTORY_DRAWCOST_AB=30`, `VICTORY_DRAWCOST_STAGES=2`, `VICTORY_CLAMP_GATHER=ab1`. Stage 1 is gather.
  - Driver `lights2/drive-gather.py`, a copy of `drive-exact.py` with owner `opus-gather` and GA lines.
- **Cache:**
  - `lights2/seed-ab` only holds translator key `b9e5a64b5e8307e3`. Main's key is `57990ba95a01fcc1`, which is why
    `ex-ab-3` translated all 3,295 shaders cold (0 cached).
  - I pre-staged `lights2/ga-ab-1/cache` as `seed-ab` plus `cache/shaders/57990ba95a01fcc1`, as lead2 does.
  - The boot found 2,924 shaders cached and translated 389.
- **Run:**
  - The world arrived at +103 s, and compiles finished at world+6 s.
  - The game was stopped at world+1651 (frame 4241) with no crash, device loss or dump.
  - Peak GPU 11.55 GiB, peak wired 13.64 GiB. The reaper was clean (2.4 GiB wired).
  - The flicker watch was background level (budget lines 0).
- **Data:** 141 drawcost periods; 27 at 4,000+ draws (14 control, 13 gather); 36 at 3,000+.

| Stage medians, 4,000+ draws | Control (n=14) | Gather (n=13) |
|---|---:|---:|
| draws/frame | 5,064 | 4,928 |
| ms/frame | 387.6 | 364.6 |
| µs/draw | 77.6 | 66.6 |
| submit / prepare / sync heaps | 348.2 / 243.4 / 63.5 | 323.1 / 217.1 / 59.6 |
| fence wait / copy-back | 85.8 / 17.5 | 85.0 / 16.1 |
| clamp-caused render-pass breaks | 102.5 | 96.0 |

| Paired (gather period minus the control period just before) | 4,000+ draws (11 pairs) | 3,000+ draws (17 pairs) |
|---|---|---|
| prelude dispatches | −1,019 (−96.9 %), 11/11 lower | – |
| ms/frame, median (mean) | −8.0 (−20.3), lower 7/11; t −0.97 | −14.6 (−16.9), lower 11/17; t −1.02; 90 % CI of the median −57.9..+16.1 |
| fence wait, median (mean) | −3.6 (−1.6), lower 8/11 | −3.4 (−1.7), lower 12/17; 90 % CI of the median −3.9..−1.2 |
| draws, median | +84 | +83 |

- **Excluding the Metal-trace record and export window** (15:46:32–15:49:50Z, which overlaps both stages):
  - 3,000+ draws keeps 8 pairs: frame −14.9 median (−4.0 mean), lower 5/8; fence wait −3.3, lower 6/8.
  - 4,000+ draws keeps only 3 pairs.
- **Regression over the 36 periods at 3,000+ draws:** fence wait = 45.8 ms + 8.0 µs·draws + **1.3 µs per prelude
  dispatch**. The same fit for frame time gives no usable coefficient: the frame is dominated by CPU-side scene noise.
- **Control fit (ms on draws, 4,000+):** the gather periods sit at a residual median of −39.6 ms (mean −16.7) against
  +13.6 for the control's own periods. They are below the fit in 7 of 13, against 6 of 14 for the control: noise.

### Metal System Trace (60 s from frame 3241, 5,254 draws; `lights2/gather/ga-ab-1-trace/`)

| Per frame, medians of 2 periods each | Control | Gather |
|---|---:|---:|
| draws | 3,828 | 4,460 |
| encoders (compute / render / blit) | 355.1 (140.7 / 183.8 / 30.6) | 355.0 (140.6 / 183.2 / 31.1) |
| GPU busy, ms | 65.2 | 63.7 |
| compute / fragment / vertex channel, ms | 45.7 / 15.2 / 5.9 | 42.9 / 16.4 / 6.1 |

- By encoder label (`trace-labels.py`), no group moves by more than ~1.2 ms.
- `Compute Command 0` comes about 14 times a frame, about one per submission (12–13 a frame). Preludes therefore do not
  get command buffers of their own, and their clamp work cannot be attributed to an encoder.
- The trace export ran during the boot; the paired results above with and without that window agree.

## 6. Next (not done here)

1. **Merge `gather`.** Off by default it changes nothing. On, it is strictly less GPU work with identical arguments. A
   recipe slot is optional: a few ms of GPU time.
2. **Windows for indirect dispatches.** About 800 single inline clamp passes a frame remain, each with two UAV barriers,
   our own pipeline and root signature, and a re-bind of the title's next dispatch.
   - By this boot's 1–3 µs of GPU per clamp dispatch, they are worth at most ~1–2.5 ms of GPU.
   - The title-thread re-bind cost is not measured.
   - The generation rule would split them often: the title's passes write the arguments just before dispatching them.
3. **The frame is host-bound.** Submission prepare is ~240 ms and title record prep ~425 ms summed at 5k draws, against
   a fence wait of ~85 ms. No clamp change will move the frame much.

## Slot note (for `SLOT-RULES.md`)

- **14:40Z:** an OpenCode session ran `mactrack2/run.sh play-now` (deployed exe, non-diagnostics) without taking
  `slot.lock`. My build waited for it.
- **15:11:33Z:** the lights2 lane handed the lock to the owner ("your game - driver stopped, play freely"). The
  SIGTERM that stopped its `l2-b` driver also killed the game, through the driver's `finally` `wineserver -k`. So the
  lock stayed held with no game.
- **15:41:47Z:** after 30 minutes with no game process, I removed it under the stale rule.
- **15:41:50Z:** my queued runner claimed the slot. The perdraw and lead2 lanes queued behind it, and perdraw took the
  slot at 15:52:18Z.
- **15:41:55Z:** lead2's own stale-lock removal raced my claim and deleted my fresh lock. It restored the owner line
  verbatim at 15:42:06Z (`lights2/times.txt`). That was during my test re-run, before the boot started at 15:42:16Z.
  No one else claimed the slot in those 11 s, so the A/B is unaffected.
- A driver that hands the game to the user should not kill it on exit.
- **Self-match:** a stale-lock watcher must match process *names* (`ps -o comm=`), not command lines. My first one
  matched its own command line, which contained `wineserver`, and backed off.

## Files

- `lights2/gather/`:
  - `times.txt`;
  - test logs `pre1-*` and `gather1-*`, build and check logs;
  - `ga-ab-1.out`, `ga-ab-1.analysis-4000.txt`, `ga-ab-1.trace-analysis.txt`;
  - `trace-watch.py`, `trace-ab.py`, `trace-labels.py`, `prebuild.sh`;
  - the trace exports in `ga-ab-1-trace/`;
  - `victory.exe`.
- `lights2/run-gather.sh`, `lights2/drive-gather.py`, `lights2/gather-ab.py` (analyzer: `gather-ab.py LOG --min-draws N`).
- Log `logs/ga-ab-1.log`; captures `shots/ga-ab-1/`; run dir `lights2/ga-ab-1/`.
