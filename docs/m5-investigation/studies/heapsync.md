# Heap sync: changed-range sync (`VICTORY_HEAP_SYNC_RANGES`) and per-stripe waits (`VICTORY_SYNC_NOWAIT`) (heapsync lane, 2026-11-28)

Branch `heapsync` at `cbad07bd`, one commit on main `34cb9673`. The worktree is `mactrack2/src/VIctory-macOS-heapsync`
(locked). Both switches are **off by default**, and with both unset the sync takes the old page path.

The exe is built from `cbad07bd` (diagnostics) and pinned as `lights2/heapsync/victory.exe`, sha256 `dc8fd364…`. Its
file name stays `victory.exe`, which keeps the Metal cache warm.

Nothing was merged, pushed or deployed. `~/Leonida/victory.exe` was not touched.

## Bottom line

**The copy is not what costs.** I measured the deep robbery scene on 38 control periods over two boots, keeping
periods with at least 3,000 draws a frame (median 4,400). The sync's thread time a frame splits as follows:

| Part of the sync, per frame (stage-0 medians) | Thread time | Share |
|---|---:|---:|
| Reading the pages (348 pages, 22.8 MB; 713k slots) | 7.4 ms | — |
| The trackers' takes | 8.6 ms | — |
| Checking records (compare, view lookups) | 10 ms | 4 % of the check |
| **Re-making slots whose record really changed** | **253 ms** | **96 % of the check** |

- **What changes.** About 30,200 slots a frame are made again. That is 4.3 % of the slots read, about 2,300 per
  submission, or 0.2 % of the 1.2 M-slot heap per submission. These are real changes: the title writes new views into its
  heap, about 30k a frame. Each costs about 8.4 µs to make.
- **Where `sync heaps` goes (63 ms a frame).** 44.6 ms is the wait for the background round, which itself runs 48 ms a
  frame. The rest is the submission's own sync.
- **The round's share.** Rounds read 188 of the 348 pages and make 14,600 of the 30,200 slots (130 ms of thread time).
- **Pages checked whole because a view was forgotten:** 18 of 348 a frame (5 %). Most pages are either byte-identical
  (138) or compared chunk by chunk (182).

**`VICTORY_HEAP_SYNC_RANGES`: no measurable effect. Verdict: keep it off (drop).** On 18 adjacent deep pairs:

| Measure | Paired median delta | Lower in |
|---|---:|---:|
| `sync heaps` | −1.2 ms (−1.7 %) | 10/18 |
| ms/frame | −1.6 ms (−0.2 %) | 9/18 |

The switch removes the 5 % of pages checked whole and about 5 % of the slots looked at. The cost it could not touch is
the 30k real remakes.

**`VICTORY_SYNC_NOWAIT`: the wait drops, the frame does not. Verdict: keep it off.** On 18 adjacent deep pairs:

| Measure | Paired median delta | Lower in |
|---|---:|---:|
| Wait | −8.1 ms (−20 %); stage medians 41.3 → 29.7 ms | 16/18 |
| `sync heaps` | −2.0 ms (−3.8 %) | 13/18 |
| ms/frame | +15.8 ms (+4.1 %); range −79 to +97, noise | 8/18 |
| Round time | +5.8 ms | 4/18 |
| Remake thread time | +22.7 ms | 4/18 |

- **Little is left to claim.** Submissions index the main view heap, which is where all the work is. The round's five
  workers have claimed almost every stripe of it before the submission arrives. Submissions made only 3 stripes a frame
  themselves and waited for 32 in flight.
- **The skipped wait becomes contention.** The round then overlaps the submission's own work. The same remakes cost more
  thread time, and the guard lock wait goes up (+4.5 ms).

**The next lever is the cost of a remake, not the copy or the wait.** Lead: the drawcost lookups show `shadow::exact`
making about 367 new host copies a frame for about 226 ms, roughly 615 µs each (`exact-new-ms`). The lookups count
every thread, so I have not separated the heap sync's part from the draws'.

## 1. Instrumentation (step 1)

With `VICTORY_DRAWCOST=1` the drawcost line ends with a new ` | heap-sync:` section. It is always printed, after the
lookups section. Every field is named once, so the lanes' unanchored readers (`dc.py`, `side.py`, `stages.py`) still
match their earlier fields; a test pins this.

```
| heap-sync: syncs 25.5 whole 24.1 rounds 12.7 round-ms 76.4 waited-ms 80.1 take-ms 7.0 taken 411 copy-ms 8.5
  verify-ms 377.1 remake-slots-ms 366.4; pages 411 same 148 diffed 252 full 11 epoch-full 11 chunks 43392;
  slots 841318 looked 153642 changed 40032 (4.758 %); round-pages 212 round-changed 18612 round-check-ms 190.6;
  stripes 300 of 7326 claimed 0 waited-stripes 42 not-waited 0.0
```

(This is `hs-ranges-1` frame 3871, 5,947 draws, stage 0. All values are per frame. Times are summed thread time,
except `round-ms` and `waited-ms`.)

| Field | Meaning |
|---|---|
| `syncs`, `whole`, `rounds` | Sync calls, heaps taken whole (heap-indexed, sampler, or every heap in a round), rounds on the heap-sync thread |
| `round-ms` | The rounds' wall time on the heap-sync thread |
| `waited-ms` | Submissions waiting for rounds (`wait_sync_round`) or for stripes in flight |
| `take-ms`, `taken` | Time in the trackers' takes, and the pages they returned |
| `copy-ms` | Reading the pages (`safecopy` or the kernel) |
| `verify-ms` | `sync_slots_bytes_with`, including remakes |
| `remake-slots-ms` | The remakes alone: `mirror` of each slot whose record changed |
| `pages`, `same`, `diffed`, `full`, `epoch-full` | Pages read; of them byte-identical to the last read, compared by 64-byte chunk, every slot checked, and checked whole only because views were forgotten |
| `chunks` | 64-byte chunks that changed |
| `slots`, `looked`, `changed` | Slots in the pages read, slots whose record was looked at, slots made again, and that share of `slots` |
| `round-*` | The rounds' part of the above |
| `stripes`, `claimed`, `waited-stripes`, `not-waited` | Stripes made and the stripes of the heaps taken whole; stripes a submission made out of a round; stripes it waited for; rounds not waited for |

The counters live in `crate::drawcost` (per-thread, summed). They cost nothing while the profile is off. They also count
the old page path, so the control arm measures itself.

## 2. The changes (`cbad07bd`, +1,029/−86 in 3 files)

### `descriptor/host.rs`

- `sync_slots_bytes` becomes `sync_slots_bytes_with(.., narrow: Option<frame>) -> SyncStats`. With `narrow` `None` it
  behaves exactly as before; `sync_slots_bytes` is the `None` wrapper.
- With `narrow` (ranges), a whole page that has bytes kept from its last read is compared chunk by chunk. This holds even
  when views were forgotten since, and then the slot's `ready` record is not trusted in the changed chunks.
- Forgotten views in unchanged records are still found. The first sync in each presented frame that finds a block not
  verified since a forget checks every slot (`block_frame`, one stamp per 128-slot block). Before, such pages were checked
  whole at every sync.
- Blocks are stamped verified (`block_forgot`) only after a whole check.
- `MADE_STRIPE` (4096) is now `pub(crate)`, for the stripes in `descriptor.rs`.

### `descriptor.rs`

- **`Dirty`, one per heap: the dirty-range list kept in stripes** (step 2).
  - It holds the runs that syncs took from the heap's tracker and have not made yet, by stripe of 4,096 slots: `Made`'s
    stripes, cut at whole pages (two pages for views, one for samplers).
  - A stripe nothing was written in has no runs and is never read.
  - Runs that overlap are joined, so a page taken twice before it is made is made once.
  - A thread claims one stripe at a time and gives it back when the claim drops, which happens even on a panic.
  - A per-heap take lock is held from a take until its runs are added. A sync that takes after another therefore always
    finds the earlier sync's runs, either still there or claimed.
- **The stripes path** (`take_heaps` → `drain` → `make_claims`).
  - It is used whenever either switch is asked: `1`, or `abK`, from the start of the run.
  - The calling thread claims and makes stripes, and with `VICTORY_SYNC_FINE` the pool's threads do too (spawned tasks).
  - It then waits only for claims of those heaps that others had in flight.
  - The old page path is `sync_pages`, unchanged.
- **`VICTORY_SYNC_NOWAIT`** (step 3). `wait_behind_round` does not wait while the switch is on.
  - The submission's own sync drains the heaps it takes whole. It claims what the round has not claimed yet, and waits only
    for that heap's stripes in flight.
  - Heaps it reads through tables are still read slot by slot from title memory, so the round's pending runs there do not
    matter to it.
  - The round goes on with the rest. It runs as the lock's holder, as before.
- **Switches.** `VICTORY_HEAP_SYNC_RANGES` and `VICTORY_SYNC_NOWAIT` take `1` or `abK`. Each logs one start-up line
  (`… asked=Stage(1)`).
- **Round time.** Rounds are timed: `HsRounds` and `HsRoundTicks`.

### `drawcost.rs`

The new counters (`Hs*`) and the section, with a test pinning field uniqueness.

## 3. Invariants

- **Off.** With both unset, `stripes_asked()` is false, `How.stripes` is false, and the sync is the old `sync_pages`
  path. Every `SyncPage` there has `narrow` `None`, so `sync_slots_bytes_with(None)` behaves as before.
  - The only additions on that path are the counters (one relaxed load when the profile is off) and an atomic
    `Dirty::idle` check per heap.
- **Ranges.** A slot whose record bytes changed is always looked at, because the cache diff catches it. A slot whose view
  was forgotten while its bytes stayed the same is nulled by the next frame's whole check. Until then it keeps its host
  view and the resource that view holds, as every slot of a page nobody wrote already does.
  - Pinned by `narrow_syncs_look_only_at_changed_records_and_find_forgotten_views_once_a_frame`.
- **Nowait: nothing taken is lost.**
  - Takes and their adds are serialized per heap.
  - A submission's drain loop ends only when no unclaimed run is left in its heaps. It then waits for every claim
    numbered up to the last one given out.
  - A pool task that starts late can only claim runs added after that point, which are not this submission's.
  - Pinned by `a_sync_makes_what_a_round_left_and_waits_only_for_stripes_in_flight`: a round holds stripe 0, and the
    submission makes stripes 1–2 and blocks until stripe 0 is given back.
- **No new lock order.**
  - Waiters hold no lock while they wait: not `SHADER_HEAPS`, not a take lock.
  - Stripe makers run as the holder (`Host::quiet` takes no lock) and never wait for the submission lock.
  - Heaps dropped mid-claim are skipped: `sync_page` re-checks the registration, and the `Dirty` is an `Arc`.
- **A/B stages (`abK`).** The stripes path is used from the start whenever a switch is asked. A round begun in one stage
  is therefore what the next submission finds in any stage. Ranges is decided per stripe, from the stage at that moment.

## 4. Verification (tests)

All runs use the worktree at `cbad07bd`, the target dir `mactrack2/targets/heapsync` (an APFS clone of
`targets/memsync`) and the Wine prefix `targets/heapsync-prefix`. Both were removed after the boots
(`trim-lane.sh heapsync`); the pinned exe in `lights2/heapsync/` stays. They ran under `slot.lock` (owner `opus-heapsync`) from
12:31:32Z to 12:37:51Z. No game was running.

| Check | Result | Log (`lights2/`) |
|---|---|---|
| Focused Wine run (`descriptor::`, `drawcost::`) | ok, 72 passed (the 5 new tests among them) | `heapsync-t-gpu-focus.log` |
| Full `victory-gpu`, switches off | 588 passed, 1 failed, 23 ignored: the known `list::tests::unordered_access_clears_have_the_same_slots_in_both_layouts` | `heapsync-t-gpu-full-off.log` |
| Same, `RANGES=1 NOWAIT=1` + `NARROW_DESCRIPTOR_SYNC`, `HEAP_SYNC_BEHIND`, `DRAWCOST` | 588 passed, the same 1 known failure | `heapsync-t-gpu-full-on.log` |
| Same, `RANGES=1` + the recipe's sync switches (`SYNC_FINE`, `SYNC_IN_PLACE`, `MADE_STRIPES`, `HEAP_SYNC_BEHIND`, `NARROW`) | 588 passed, the same 1 known failure | `heapsync-t-gpu-full-ranges.log` |
| nodiag `cargo check -p victory` | pass; the 4 warnings already on main (`has_worker`, `summary`, `log`, `line`) | `heapsync-check-nodiag.log` |
| Release build (diagnostics) | pass, sha256 `dc8fd364e887…373ae`; `VICTORY_HEAP_SYNC_RANGES`, `VICTORY_SYNC_NOWAIT` and `heap-sync: syncs` ×1 each | `heapsync-build.log` |
| Recipe self-check with this exe | PASS (58 of 58) | — |

- **The count.** 588 is the 585 reference, less memsync's 2 unmerged tests, plus this branch's 5 tests:
  - `dirty_stripes_cut_join_and_hand_out_each_run_once`
  - `narrow_syncs_look_only_at_changed_records_and_find_forgotten_views_once_a_frame`
  - `stripes_make_the_records_pages_make_on_threads`
  - `a_sync_makes_what_a_round_left_and_waits_only_for_stripes_in_flight`
  - `drawcost::tests::the_heap_sync_section_names_its_fields_once`
- **One test changed.** `a_round_begun_behind_is_waited_for_once` now expects no wait when the suite runs with
  `VICTORY_SYNC_NOWAIT=1`. Its first "on" run failed on exactly that, as designed.

## 5. The boots

| Boot | Time | Arm switches (besides the recipe) | End |
|---|---|---|---|
| `hs-ranges-1` | 12:44:03–12:54:05Z | `VICTORY_HEAP_SYNC_RANGES=ab1` | 600 s, frame 4416 (world+1430) |
| `hs-nowait-1` | 12:54:08–13:04:10Z | `VICTORY_SYNC_NOWAIT=ab1` | 600 s, frame 4439 (world+1515) |

- **How they were run.** Each boot is a within-boot A/B: `VICTORY_DRAWCOST_AB=30 VICTORY_DRAWCOST_STAGES=2`, so
  30-frame periods alternate stage 0 (control) and stage 1 (the switch) through the same scene.
  - Both used the play7 route, seed `lights2/seed-ab`, the full recipe with self-check, nice 0.
  - They ran through `lights2/drive-heapsync.py`, a copy of `drive-lights2.py` with owner `opus-heapsync` and its own
    hold and cmd files, from `lights2/run-heapsync-boots.sh`.
- **Health.** Neither boot had a panic, device loss, hang, dump or unhandled exception, and the reaper was clean after
  both.
  - Peak GPU was 11.6 and 11.1 GiB, peak wired 13.3 and 12.8 GiB.
  - The one `unordered buffer view empty` warning appears once in the control boots too.
  - Flicker null reads were 43,296 and 45,948. Other 600 s boots of main on the same seed had 43–46k (`nopr-1`, `ram2`,
    `confirm-1`).
- **Data.**
  - Logs: `logs/hs-ranges-1.log` and `logs/hs-nowait-1.log`.
  - Analyzer: `lights2/heapsync-ab.py LOG --min-draws 3000`. It prints the deep periods, the stage medians and the
    adjacent stage-0 → stage-1 pairs.

### Deep-period medians (≥3,000 draws/frame)

| Boot / stage | n | draws | ms/frame | prepare | sync heaps | waited | round-ms | pages | changed | remake ms (thread) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hs-ranges-1` 0 (control) | 19 | 4,412 | 341.6 | 199.3 | 63.1 | 44.6 | 48.0 | 348 | 30,233 | 252.7 |
| `hs-ranges-1` 1 (ranges) | 19 | 4,524 | 347.6 | 195.0 | 64.8 | 45.2 | 47.3 | 333 | 31,622 | 273.9 |
| `hs-nowait-1` 0 (control) | 20 | 4,184 | 339.5 | 200.1 | 58.5 | 41.3 | 49.9 | 337 | 29,354 | 245.2 |
| `hs-nowait-1` 1 (nowait) | 18 | 4,304 | 347.5 | 206.6 | 52.6 | 29.7 | 53.0 | 342 | 30,212 | 258.5 |

Paired deltas (stage 1 minus the stage-0 period just before it, 18 pairs each):

| | ms/frame | sync heaps | waited | verify (thread) | slots looked |
|---|---|---|---|---|---|
| ranges | −1.6 (−0.2 %), lower 9/18 | −1.2 (−1.7 %), 10/18 | +1.8, 7/18 | −1.9 | −5 % |
| nowait | +15.8 (+4.1 %), lower 8/18 | −2.0 (−3.8 %), 13/18 | **−8.1 (−20 %), 16/18** | +23.0 | −12 % |

- **The stage-0 stripes path is not slower than the old path.** At ≥4,000 draws it ran `sync heaps` at 66.4 ms
  (ranges boot) and 60.7 ms (nowait boot), against 73.2 ms in `st-ctl-2` (deployed main, page path). Frame time was 336–351
  ms against 346 ms. The runs differ, so this is not a measured gain.
- **Nowait in detail.** Submissions skipped all 12.1 rounds a frame, made 3 of the round's stripes themselves and waited
  for 32.5 in flight (about 2.7 per submission).

## 6. What would move `sync heaps` next (not done here)

1. **Cheaper remakes.** About 30k slots a frame really change; at about 8.4 µs each that is the whole cost, on rounds and
   submissions alike.
   - Lead: `exact-new-ms` (`shadow::exact` making a new host copy with its tracking) is about 226 ms a frame for about 367
     copies.
   - That counter is summed over every thread, so a counter split by caller (heap-sync remake against draw) should come
     first.
2. **Remakes that copy.** Slots the title re-points at the views it uses every frame could copy a made descriptor
   instead. The view cache already copies 84 % of what draws make.
3. **Nothing on the copy, the take or the forgotten-view checks.** Together they are under 30 ms of thread time a
   frame. The memsync fallback is not a lever either (`memsync.md`).

## Slot note (for `SLOT-RULES.md`)

At 12:37:51Z I released `slot.lock` early, because the Comptime lane asked for "a ~12 s build" window. Its runner took the
slot one second later for a full boot (`metal-comptime`, owner up to 38 min, ran about 6 min). My boots then started at
12:44.

A slot released for a peer's short build should be handed over explicitly, for example with an owner line naming them
and the time allowed. Otherwise a queued boot driver takes it.
