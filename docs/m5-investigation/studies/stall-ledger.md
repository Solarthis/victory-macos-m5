# Stall ledger outside the host copy path (2026-11-28, research lane, no boots)

All numbers below come from logs that already existed. Nothing was booted or built, and no worktree was edited. The
scripts that produced the numbers are in `mactrack2/lights2/stall-tools/` (`dc.py` parses the drawcost lines, `win.py`
gives window medians, `side.py` attaches the copystat, heap-sync and queue lines to each period, and `reg.py` runs the
regressions). The raw medians are in `stall-tools/win.out`.

## 0. Correction to the brief: we are not at 26.6–29.1 fps

- **The 26.6–29.1 fps figure is the field comparator, not this port.** `PAUSED.md:15` says: "Field: VI-BR-PORT
  26.6-29.1 fps 1080p Series S".
- **Our measured frames on the play recipe:**

  | Scene | Frame time | fps |
  |---|---:|---:|
  | Late robbery scene, ≥5k draws (mp-1, below) | 595.7–688.6 ms | 1.45–1.68 |
  | Cell / route, 3–5k draws | 330–351 ms | 2.9–3.0 |
  | Light, 1.1–1.3k draws | 187 ms | 5.3 |

- **A steady 30 fps (33.3 ms) needs these cuts:**
  - **−562 ms/frame in the late scene**, starting from the stacked arm;
  - **−297 ms/frame in mid scenes.**
- **The deployed exe (`3d8eceb5`/`71c1e819…`, lights2 ports, all off by default) has never been booted.** The newest
  code that was measured is `44013b1a` (mp-1, b2-*). The 5k6-1 and ram3-control boots ran `cba43d69`.

## 1. How a frame divides (from the code, checked against the logs)

- **`Host::execute` (`host.rs:2100`) runs synchronously inside the title's `ExecuteCommandLists`.**
  - It holds the `submitted` mutex from prepare to copy-back (`host.rs:2116`).
  - It blocks on the GPU after **every** submission (`host.rs:2369–2375`, `wait_for` at `host.rs:1933`).
  - There are 11–12 submissions a frame.
- **The drawcost `submit` value is prepare + execute call + wait + copy-back** (`drawcost.rs:733`). The submission-lock
  wait is not part of it and is 0.0 here.
- **Every period therefore satisfies `frame = gap + prepare + execute + wait + copy-back`.**
  - The **gap** is the time the submitting thread spends outside `Host::execute`: waiting for the title's recording
    threads, the pump, and the title's own work.
  - Check, mp-1 L99616: 324.4 + 209.7 + 0.3 + 69.3 + 84.9 = **688.6** ✓.
  - Check, mp-1 L109389: 246.1 + 263.6 + 0.2 + 69.2 + 17.2 = **596.3** ✓.
- **Title-thread timers are summed over threads.** These are `prep`, `disp-prep`, `tables` and `mirrors` (`tables` sits
  inside prep and disp-prep, see `draw.rs:590/790/1233`; mirrors sit inside tables, see `draw.rs:1491`). Below they are
  turned into wall time with a fitted slope, never added directly.

## 2. Windows used

The late window is the play7 robbery tutorial with the camera held fixed and zero pipeline backlog, as in
`opus-merge-protect.md`.

| Window | Log lines (periods) | Draws | Frame ms | Rep. line (median period) |
|---|---|---:|---:|---|
| **Late, recipe default** (mp-1 stage 0) | L87482–L112343 (27) | 5,305 | **688.6** | L99616 |
| **Late, + protect/prepare2 stack** (mp-1 stage 1) | L87834–L112622 (38) | 5,548 | **595.7** | L109389 |
| Mid, recipe default (mp-1 st0, 3–5k draws) | L14315–L85692 (69) | 3,937 | 338.8 | L23391 |
| Mid, stack (mp-1 st1, 3–5k draws) | L13851–L85347 (67) | 3,746 | 330.0 | L56206 |
| Light, stack (mp-1 st1, 300–1,500 draws) | L16293–L78299 (9) | 1,132 | 187.2 | L78299 |
| b2-ctrl heavy (`44013b1a` + recipe) | L19823–L25651 (22) | 4,716 | 351.4 | L22457 |
| 5k6-1 warm window (`cba43d69`) | L90271–L97662 (34) | 3,733 | 703.6 | L92977 |

## 3. Ranked stall ledger: wall-clock ms/frame, late scene

Rows are ranked by stack-on ms/frame. Delta 0 (§5) should make that arm the default; the recipe-default column is what
`run.sh` boots today. The values are window medians, so a column need not add up exactly; the representative lines in
§1 do.

| # | Class | Recipe default | Stack on | Intrinsic / port | Evidence | Owner |
|---:|---|---:|---:|---|---|---|
| **1** | **Submission gap** (frame − submit) | **318.9** | **278.3** | Intrinsic ≤ 4–7 ms (light-frame gap median 3.8, L78299 7.4). **Port ≥ 271 ms.** | L99616 gap 324.4; L109389 gap 246.1; regressions §4 | not copies |
| 1a | ↳ pump outside host submissions (inside the gap) | 1.3 | **23.1** | port; appears with the stack in the late scene only (mid stack 1.3) | queue line L109387: `pump_ms=69.4 longest_ms=383.1` | not copies |
| **2** | **Submit prepare, non-copy part** | **132.4** | **138.7** | port | L99616 / L109389 | not copies |
| 2a | ↳ sync heaps (descriptor records the title wrote as bytes) | 92.2 | 88.5 | port | L109389 `sync heaps 85.3`; L109310 "heap slots the title copied 82.7 ms (633,277 slots)" | not copies |
| 2b | ↳ deferred minus refresh batches (slot steps 56.4k/55.8k a frame, GPU-write and other steps) | 31.4 | 39.9 | port | deferred 102.5/119.0 − refresh batches 71.1/79.1 (copystat L109310) | not copies |
| 2c | ↳ evict / preludes | 7.9 / 0.9 | 9.1 / 1.2 | port | L109389 | not copies |
| **3** | **Sync wait: GPU fence, serialized per submission** | **69.1** | **67.0** | GPU busy time (title work as translated, plus D3DMetal, plus our clamp passes) is the intrinsic-ish part; **the serialization is port** | L99616 wait 69.3; L109389 wait 69.2; `host.rs:2369` | not copies |
| 3a | ↳ heap-sync round wait (inside 2a, not additive) | 15.8 | 15.6 | port | L109332 "12.19 ms/frame waited for them" | not copies |
| 3b | ↳ title fence waits / present pacing | 0 / 0 | 0 / 0 | — | L109387 `fence_waits=0`; L109303 "frame waits: 20, 20 of them ended at once" | — |
| 4 | Read-back: copy-back of GPU-written title memory | 89.3 | 15.6 | port | L99616 84.9 → L109389 17.2 | **copy lane** (fix: Delta 0) |
| 5 | Copy-path part of prepare (refresh batches + heap texture uploads) | 82.2 | 90.2 | port | copystat L109310 "107.3 ms in refresh batches … heap texture uploads 16.4 ms" | **copy lane (excluded)** |
| 6 | GC / pool delay | ≈1.9 | ≈1.9 | port, negligible | L112516 xmem "pool 165 calls … 32.5 ms" per 10 s × 0.596 s/frame; L112428 `gc delay: 7 blocks held … 0 passed on after the delay`; L112593–L112598 `pool delay … 0 lost` | — |
| 7 | Traps (SSE4a; clzero is 0 under `PATCH_CLZERO`) | ≈0.4 wall | ≈0.4 wall | port | 98–117 a frame × 16.8 µs (`opus-drawcost.md`, bottom line item 4) = 1.6–2.0 ms summed × slope 0.197 | — |
| 8 | Execute call / host draw calls | 0.3 / 1.5 summed | 0.2 / 1.5 summed | — | L109389 | — |
| 9 | Texture read-backs | ≈0 | ≈0 | — | L109336 "2.2/frame, 0.1 KB/frame" | — |

### Driver classes (they overlap rows 1–2 and are not additive)

| Driver | Recipe default | Stack on | How it was derived | Evidence |
|---|---:|---:|---|---|
| **View churn**: mirrors made, view-cache makes, title descriptor bytes re-synced, exact buffer copies, `VIEWS` growth | **≈426** | **≈388** | gap × mirror/tables (318.9 × 1,992/2,102 = 302.2; 278.3 × 1,020/1,096 = 259.1), plus rows 2a and 2b | Mirrors made 65.0k / 66.9k a frame; view cache made 9.0k / 9.4k; synced slots 633–677k a frame; exact copies built 822 / 430 a frame (L109334: 26,414 asked, 375 made); Rust heap **10,227 MB late** (L109299) against 5,567 MB mid |
| **Draw-record growth**: per-draw cost rising over a run at the same draw count | **+232** | **+107** | (late µs/draw − mid µs/draw) × late draws: (129.8 − 86.1) × 5,305 and (107.4 − 88.1) × 5,548 | 5k6-1 at matched draws (3,602 → 3,729): **+330.2 ms** (`5k6/5k6-1/analysis.md`). play7 L34622 → L73032: 335.2 → 1,308.4 ms at 4,274 / 4,283 draws while Rust heap went 3.9 → 6.8 GB. ram3, 6–8k draws: control 1,043 ms at 6.8 GB heap (L66799–L83211) against RAM 541 ms at 4.2 GB (L32688–L68173). In the 3–6k bins the two arms are equal (372–402 vs 373–375 ms) |

## 4. What drives the gap, and the intrinsic / port split

- **Regression on recipe default** (mp-1 stage 0, 105 periods ≥3k draws from frame 2,600):
  gap = −111.5 + **0.197** × tables (R² **0.95**).
  - The submitting thread waits on about 5 recording threads (1/0.197 ≈ 5.1).
  - About 111 ms of the recording runs while the submission is in progress.
- **Regression with the stack on** (101 periods):
  gap = −190.4 + 0.309 × tables + **3.13 × decompressions (k/s)** + 1.9 × draws (k) (R² 0.72).
  - Binned by compressor traffic:

    | Decompressions | Gap | Draws | Line |
    |---|---:|---:|---|
    | 8.6k/s | 39.5 ms | 4,017 | L31805 |
    | 18.2k/s | 194.3 ms | 4,629 | L50075 |
    | 26.7k/s | 259.3 ms | 5,380 | L79335 |

- **Memory in mp-1** (`mergeprotect/mp-1/vm.csv`):

  | | Mid (frames 2,600–4,600) | Late (≥6,600) |
  |---|---:|---:|
  | Compressions / decompressions per 5 s | 29.8k / 31.4k | **118.7k / 118.4k** |
  | Compressed | 4.19 GB | 5.68 GB |
  | Swap | 1,038 MB | 1,652 MB |
  | Free | 0.06 GB | 0.06 GB |

  The late scene is thrashing.
- **Title-thread CPU** (5k6-1 `threads.csv`, window f6606–6938, 705.7 ms/frame):
  - The **process used 2,014 ms CPU per frame, which is 2.85 of 10 cores.** Frames are bound by serialization, not
    throughput.
  - **Port work on the critical-path threads:**
    - the submitting thread `7ff2068e50e0` ran 372.8 ms/frame;
    - **5 recording workers** (`7ff206a3f0e0…a470e0`) ran 146–224 ms/frame each, **53–84 ms/frame of it sys**
      (faults, protects, decompression).
  - **Intrinsic title CPU:** the busiest thread outside our hooks ran **27.8 ms/frame** (`7ff20690b0e0`), and the
    other ~13 title threads ran 9–16 ms each. **The title's own CPU work fits in 33.3 ms, so essentially every CPU
    millisecond in §3 is port overhead.**
  - **Port threads off the critical path:** XMA decoder 124.9, heap sync ×4 90.4, wineserver 69.2 (50.4 sys),
    refresh ×4 31.7, held work 28.9, Rosetta exception server 23.8 ms/frame.
- **The GPU is the floor that remains** (fence wait, stack medians):

  | Scene | Fence wait |
  |---|---:|
  | Late | 67.0 ms |
  | Mid | 64.7 ms |
  | Light | 50.8 ms |

  - This adapter's GPU timestamps do not advance (`host.rs` warns about it), so title work and translation or
    D3DMetal overhead cannot be separated from these logs.
  - **Even with zero CPU overhead and perfect overlap, the late scene is ≥67 ms, which is ≤14.9 fps.** 30 fps also
    needs GPU work per frame halved. That lies outside this ledger, but it is a hard wall.

## 5. Deltas for the top three overhead classes, plus the free one

### Delta 0: recipe gap, already measured, no code

- **What:** `tools/macos/play-recipe.sh`, function `play_recipe_switches()`, lacks the stack that was merged and
  measured. Add these five lines:
  - `VICTORY_PROTECT_OWN 1`
  - `VICTORY_PROTECT_MARK 1`
  - `VICTORY_PROTECT_KNOWN 1`
  - `VICTORY_PREPARE_KEEP 1`
  - `VICTORY_EXACT_OUTSIDE 1`
- **Why it is needed:** all five default to off in code (`watch.rs:530`, `descriptor/host.rs:2449`, `shadow.rs:2582`),
  and b2-ctrl's env shows the recipe boots without them.
- **Measured** (mp-1, 34/34 adjacent pairs, `mergeprotect/ab-mp-1-same-camera.txt`):
  - **−104.7 ms/frame**;
  - copy-back −72.8 ms;
  - submit −52.6 ms;
  - EXACT mutex wait −1,134.8 ms summed.
- **Known costs** to watch in the first boot:
  - late-scene pump time +21.8 ms (row 1a);
  - guard-lock wait +32.6 ms summed;
  - protect time +31.5 ms summed.
- **Invariant:** A/B control arms must pass an explicit `=0` (in the recipe, unset now means on).

### Delta 1: rank 1, submission gap (memory-pressure part)

- **What:** build the already-written `ram-views` `bf5d9a51` and boot it with `VICTORY_VIEW_INDEX_RECENT=1048576`. It is
  off by default and has not been built.
- **Where:** `crates/victory-gpu/src/descriptor.rs` (+178), the view table:
  - `VIEWS.list` is kept in fixed 64 Ki-entry chunks;
  - the dedup index of ownerless views is bounded.
- **Invariant (#492):** entries and their generations never leave the table. Only the index forgets them, so every
  record naming an old view still resolves. Never an age cap: the #414 cap gave a black world at ~284 s.
- **Expected saving, late scene, stack on:**
  1. **Heap size.** Each entry costs 136 B in the list plus a 136 B index key. With the index bounded at 1 Mi entries
     (≈136 MB), the late Rust heap goes from 10.2 GB (L109299) to about 0.9 base + 4.65 list + 0.14 index ≈ **5.7 GB**,
     the mid-scene level. Chunking also removes the 4,352 MB doubling copy.
  2. **Compressor traffic.** At the mid-level heap, decompression was 6.3k/s (vm.csv, frames 2,600–4,600) against 23.7k/s
     late, so Δ = 17.4k/s. Gap term: **3.13 × 17.4 = 54.5 ms**.
  3. **Per-draw table cost.** Tables per draw back from 197.5 to 176.6 µs (mid) gives 0.309 × 20.9 µs × 5,548 =
     **35.8 ms**.
  4. **Total ≈ 90 ms/frame.** The lower bound, using the frame-level decompression coefficient, is 2.02 × 17.4 =
     **35 ms**.
- **What stays unfixed:** ownerless entries still accumulate at ~13k/s × 136 B = 1.8 MB/s, so a run of an hour or more
  creeps back.

### Delta 2: rank 2, prepare (serial part of sync heaps)

- **What:** a new switch, `VICTORY_SYNC_TABLE_FINE=1`, default off.
- **Where:** `crates/victory-gpu/src/descriptor.rs`, functions `sync_heaps_as` (L244) and `sync_table_slots` (L354).
- **The serial part today:**
  - `sync_table_slots` runs serially on the submitting thread, inside the `SHADER_HEAPS` read section (call at L272).
  - Only full-page work goes to the `sync_fine` pool (4 threads, 2 pages a job, L491/L509).
- **The change:**
  1. Collect `(host, start, step, count, slots)` under the read lock and release it.
  2. Split each slot set into runs of consecutive slots, cut at watch pages the way the function already cuts them.
  3. Run them on the `sync_fine` pool under `crate::host::as_holder(holder, …)`, the same way as the page jobs.
  4. Join before returning.
- **Invariants:**
  - every slot named by this submission's tables is mirrored before `ExecuteCommandLists`;
  - one page's records are updated under that page's hold, as in `sync_page`, so a title `mirror` never interleaves
    inside a page;
  - no job takes the submission lock (`Host::quiet`).
- **Expected saving:**
  1. Sync heaps takes 88.5 ms of wall time. The heap-sync pool's CPU is 90.4 ms/frame over 4 threads, about 22.6 ms of
     wall if fully parallel (5k6-1 `threads.csv`; mp-1 has no thread sample, and 5k6-1's sync heaps is 89.4 ms).
  2. The behind-round wait is 15.6 ms.
  3. That leaves **≥ 88.5 − 22.6 − 15.6 = 50.3 ms serial** on the submitting thread.
  4. If a share *s* of it is table slots, running it 4-wide saves 0.75 × *s* × 50.3, so **≤ 37.7 ms/frame**. This also
     helps mid scenes, where sync heaps is 68.1 ms.
- **Do first:** add one span (`K::SubSyncTableTicks`) around the `sync_table_slots` call, and a counter for submissions
  that fall back to a full sync because a list holds `Step::Memory` (`host.rs:2091`). Read *s* from the next boot
  before writing the pool path.

### Delta 3: rank 3, sync wait (GPU fence serialized per submission)

- **What:** a new switch, `VICTORY_RETIRE_LATE=1`, default off.
- **Where:** `crates/victory-gpu/src/host.rs`, `Host::execute`. After the last group's `ExecuteCommandLists` and `Signal`
  (L2361–L2371), hand the following to one retire thread and return to the title:
  - the submitted value;
  - the runs;
  - the copy-back set;
  - the device-lost marks.
- **What the retire thread does:**
  - `wait_for` (L1933);
  - the `mark.saw` / device-removed checks;
  - the copy-back block (L2484 on), including the bottom-of-pipe writes.
- **Who waits for retire to finish:**
  - the next `Host::execute`, before its prepare (L2121) and before `evict_unused`;
  - `pump_held(Why::Present)` (`queue.rs:701`);
  - the Signal and Wait pumps (`queue.rs:439/460`).
- **Invariants:**
  1. Still one submission at a time from prepare to copy-back. `MutexGuard` is `!Send`, so replace the hand-off with a
     retire flag and a `Condvar`.
  2. The title sees no completion before copy-back(k): no bottom-of-pipe value, fence value or present.
  3. `evict_unused` still runs only after the last submission has run.
  4. Device-lost handling stays with the wait.
  5. Copy-back now runs while title threads run. The copy lane must check the guard-table and `PROTECT_OWN` ordering,
     since the console GPU also writes asynchronously.
- **Expected saving:** the GPU of submission k now overlaps the title's own work before submission k+1.

  | Scene | Wait per submission | Title time between submissions | Saving per frame (last of 11.3 never overlaps) |
  |---|---:|---:|---:|
  | Late | 67.0/11.3 = 5.9 ms | 278.3/11.3 = 24.6 ms | **67.0 × 10.3/11.3 = 61.1 ms** |
  | Mid (gap shorter than wait) | 64.7/11.3 = 5.7 ms | 4.1 ms | **46.1 × 10.3/11.3 = 42.0 ms** |
  | Light | — | — | ≈3.5 ms |

  The copy-lane bonus in the late scene: copy-back 15.6 × 10.3/11.3 = **14.2 ms** also leaves the title thread.

### Projection

Projected late scene: 595.7 − 90 − 37.7 − 61.1 ≈ **407 ms** (≈2.5 fps) at best, 688.6 ms on today's recipe.

- These estimates overlap and are not measured.
- The rest is mostly row 1, still ~150–190 ms of recording-thread view churn, plus the 67 ms GPU floor.
- **No CPU-only path reaches 30 fps from the logs.**

## 6. Dead ends already proven (do not retry them for these classes)

| Class | Already proven | Source |
|---|---|---|
| Submission gap / draw record | `VICTORY_BATCH_RUNS` + `BATCH_FIXED`: **0 joined of 4.33 M** one-record calls. Rebinding before ~95 % of calls makes them unjoinable. | `opus-batch3.md`; WAR-LEDGER changelog 16:00Z |
| View churn | The `#414` ownerless-view age cap gives a black world at ~284 s. `#414/#492` alone do **not** bound `VIEWS` (heap 2,651 vs 2,719 MB). `VIEW_PAD_DEDUP` (`1f74371b`) is superseded. | WAR-LEDGER L95, L140, flag 3 |
| View churn | Caching D3DMetal view creates: creates cost 0.37 µs and `VIEW_CACHE` saves ~120 ms of makes. The mirror lock is already striped and staged (now 86.8 ms summed). | `opus-drawcost.md`, bottom line item 5 and §6 |
| Prepare / sync waits | `VICTORY_HEAP_SYNC_AT_SUBMIT` + `FIRST`/`BEHIND`: **+92–111 ms** pump wait. halfwave50 `SYNC_EPOCH`: slower (3.06 vs 3.36 fps). `TEXTURE_WORKERS=6` + `DEPTH_NO_TWIN`: 3 % slower. `HEAP_WORKER` / `DIRTY_ROWS` / `UNMAPPED_SPLIT`: textures are only 5–10 ms. | WAR-LEDGER L98, L154; `PAUSED.md` lights2 notes |
| Guard path (copy lane) | `PROTECT_REST` (+32.5 ms submit), `MEM_SUBPAGE` (0 net), `GUARD_SINK` (~0), `SECTION_MB=2` (+84 % syscalls) | WAR-LEDGER L96–L100 |
| Misc | `PORT_CONSTANTS` 0 ms; `CLAMP_EPOCHS` 0 on top of windows; `PLACED_AT_ONCE=all` 16 % slower upstream; `VICTORY_UNIFIED` gated (+4 GiB wired) | WAR-LEDGER; `opus-lights2.md` |
| GC / pool, traps, present, read-back textures | Not stalls (rows 6–9). Not worth a lane. | §3 |
