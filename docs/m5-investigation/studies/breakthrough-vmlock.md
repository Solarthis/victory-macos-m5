# Breakthrough hunt: Wine's one memory lock, held by our own list allocations (`VICTORY_UPLOAD_POOL`)

vmlock lane (FABLE c3e051), 2026-11-28. Branch `vmlock` at `7de6cb21`, one commit on main `04782f3c`, worktree
`mactrack2/src/VIctory-macOS-vmlock` (locked). The switch is **off by default**. Not merged, not pushed,
`~/Leonida/victory.exe` and the recipe untouched. Pinned exe: `lights2/vmlock/victory.exe`, sha256
`2d887bb7c239f84f5bd3e879b531adddbbcef736e0dc53678c4c8e99f95c9169` (diagnostics, precompiled clamp and gather form).

**Double brief.** The same brief also went to the session "FABLE high: breakthrough hunt", which took
`VIctory-macOS-break` / branch `break` / `lights2/breakthrough.md` first (`VICTORY_SUBMIT_AHEAD`: the next
submission's heap-record sync ahead of the submission lock). We agreed to keep two lanes. This report is the
other one, so it has its own worktree, branch and file name. The two changes touch different code and should stack.

## Bottom line

**The 0.2–0.5 ms that every `VirtualProtect` and every guard fault costs is not the call. It is a wait for Wine's
one virtual-memory lock, and the holder was us.**

- List method 0x4a0 (`allocate_upload`, the BVH builder's instance memory) made a fresh `VirtualAlloc2` with address
  requirements (4 GiB to 2^40) for every block, and a `VirtualFree` for each at list reset: **49 of each a frame**.
- Under Wine on macOS each such allocation walks the address space from 4 GiB up, asking the kernel about one
  mapped region after another (`try_map_free_area` → `mach_vm_region`, `mach_vm_map`), because most of what lies
  there (Metal's buffers, Rosetta's translations, host libraries) is nothing Wine mapped. **1.6 ms a call, 79 ms a
  frame**, all of it holding the lock that every guard fault, `VirtualProtect` and `GetWriteWatch` waits for.
- With the blocks kept and reused, in one in-boot A/B (25 adjacent pairs, median 4,445 draws):

| Measure, per frame | Control | Pool on | Paired median delta | Lower in |
|---|---:|---:|---:|---:|
| **Frame** | 269.7 ms (3.71 fps) | 224.8 ms (4.45 fps) | **−40.4 ms (−15.0 %)** | 21/25 |
| Submit thread: submit / prepare | 249.6 / 149.8 | 210.1 / 122.4 | −31.7 / −25.4 | 23/25 |
| Submit thread: `deferred` (refresh batches, slot steps) | 73.9 | 39.8 | **−36.7 (−49.7 %)** | 25/25 |
| Fence wait / copy-back | 82.8 / 14.7 | 74.2 / 13.2 | −7.1 / −1.6 | 20/25, 23/25 |
| Per `VirtualProtect` | 208 µs | 29 µs | −184 µs (−88 %) | 25/25 |
| Per guard fault (in our handler) | 176 µs | 38 µs | −143 µs (−81 %) | 25/25 |
| Protect / fault / watch time, summed over threads | 81 / 78 / 167 ms | 12 / 17 / 42 ms | −71 / −63 / −133 ms | 25/25 each |
| Guard lock wait | 86.7 ms | 20.4 ms | −68.3 ms | 25/25 |
| `VirtualAlloc2` for list memory | 49.3 calls, 79.4 ms | 0 calls | −79.3 ms | 25/25 |

- At 5,000+ draws (11 periods, median 5,480): **299.9 → 246.4 ms (−53 ms, −18 %)**. Light periods under 3,000
  draws (17 periods, different draw counts, so indicative only): 188.8 → 150.1 ms.
- Against the control's own fit of frame time on draws: stage 1 sits **−62 ms below it (24 of 27 periods)**.
- **What rose instead:** `sync heaps` +14.9 ms (51.7 → 66.4, higher in 24/25) and the title threads' summed record
  time +115 ms (mirror lock wait 81 → 125 ms). The recording threads no longer queue on Wine's lock, so they now
  meet on ours. The frame still falls because the submitting thread is the wall. These are the next two items.

The boot was clean (600 s, rc 0, no dump, no device loss, reaper ok). The picture was only seen in a control
period (§5).

## 1. How it was found

No lane had looked below our own counters. The drawcost line times our calls, and a call that waits for someone
else's lock looks like a slow call.

`mactrack2/5k6/5k6-1/sample-02092.txt` is a macOS `sample` of the game from yesterday's deep robbery scene
(605 ms at 1 ms, build `cba43d69`). Wine's unix side is symbolized in it. Grouped by the outermost `virtual.c`
frame (`lights2/vmlock/sample-tools/virtfuncs.py`, output in `lights2/vmlock/5k6-1-sample-analysis.txt`):

| Wine entry point | Samples | Of them waiting for the lock |
|---|---:|---:|
| `NtGetWriteWatch` | 457 | 455 |
| `virtual_handle_fault` (every guard fault, before our handler runs) | 417 | 415 |
| `virtual_locked_server_call` | 237 | 228 |
| `NtProtectVirtualMemory` | 210 | 199 |
| `get_basic_memory_info` (`VirtualQuery`) | 63 | 62 |
| `NtFreeVirtualMemory` | 62 | 61 |
| **`NtAllocateVirtualMemoryEx`** | **351** | **19** (332 working: `map_view` → `try_map_free_area` → `mach_vm_region` 180, `mach_vm_map` 59) |
| `virtual_alloc_thread_stack` | 46 | 0 (working, same search) |

- **1,490 thread-ms of waiting for that lock in 605 ms of wall time**, on the five recording threads (70–159
  samples each), the four refresh threads (64–84 each), the submitting thread (59) and others.
- **One recording thread spent 280 of its 605 samples inside the allocation itself**, a second one 52.
- The only runtime `VirtualAlloc2` with a null base on recording threads is `list.rs` `Upload::new`. The live count
  in every world log ("list upload memory 107–117 blocks") is what one frame holds.

The boot then confirmed it on current main with counters of its own (§4): the control stages measure the
allocations directly.

## 2. Ranked ideas

Expected ms are per frame at 4–5.5k draws, on top of the row above them where they stack.

| # | Idea | Expected ms | Risk | Evidence / state |
|---:|---|---:|---|---|
| **1** | **Keep list upload memory (`VICTORY_UPLOAD_POOL`)**: no `VirtualAlloc2`/`VirtualFree` pair per block, so Wine's memory lock is free for guards | **−40 measured** (−15 %, 21/25); −53 at 5k+ | low: same bytes, same registrations; 597 Wine tests pass off and on | **built and measured here** |
| 2 | **`sync heaps` off the submitting chain** (the peer lane's `VICTORY_SUBMIT_AHEAD`), now the largest part of prepare: 66 of 122 ms, and it grew by 15 ms when the lock went | −30 to −60 (the peer's estimate; its A/B is its own) | medium-low | peer lane `break`, built, boot `br-ab` run; should stack with #1 |
| 3 | **The rest of Wine's lock**: thread stacks (the title's audio makes a CoreAudio stream and a Wine thread per voice: 101 `audio_client_timer` threads alive, `NtCreateThreadEx` 54 of 605 samples in 5k6-1; 7 of 110 and 3 of 144 in today's two samples), a title thread polling disk space through mountmgr (255 of 605 samples, holds the lock across a server call), file reads under the lock | −5 to −15 | low-medium: cache `GetDiskFreeSpace*` in the HLE for a second; thread stacks need a Wine patch or a voice pool | samples in `lights2/vmlock/`; not started |
| 4 | **Guards after the lock**: 380 protects + 440 faults a frame are now 12 + 17 ms of thread time. Raw `mprotect` behind Wine's back, or longer rests, are no longer worth their risk | ≤ −5 | medium (write-watched pools would loop) | closed by #1's numbers |
| 5 | **Title threads' mirror lock** (wait 81 → 125 ms summed once they stop queueing on Wine): `TablePlan`, coarser stripes | 0 mid (gap 8.6 ms); −20 to −50 late, where the gap is 250–320 ms | medium | drawcost `mirror-lock`; not started |
| 6 | **Two submissions in flight, step 2** (refresh ahead for copies the last submission's shaders do not write) or **one chain a frame** (join the 11–14 host submissions by applying earlier lists' bottom-of-pipe values when testing later waits) | −20 to −40 of the 74 ms fence wait | high: write sets are declared whole (48 GB a frame "declared written"), copy-back order | design only |
| 7 | **`VICTORY_UNIFIED=1`** (xmem views in place): with #1 the tracking it removes costs ~30 ms of thread time, not ~330 | −10 to −30 (refresh copies, copy-back 13 ms) | high: +4 GiB wired, never booted | built, unbooted |
| 8 | **Empty indirect draws**: ~80 % of draws are one-record `ExecuteIndirect` whose arguments the GPU writes; a culled one costs the full CPU bind. Count them first (the clamp pass already reads every record) | unknown: census first | medium-high (a frame of pop-in if skipped by last frame's count) | not started |
| 9 | **Ring views with no remake** (placed/CBV at new ring addresses bound as parent + offset) | −40 to −65 | high: translator change, re-keys every shader, days | not started |

The brief's leads:

- **(a) The 87 ms fence wait.** 74 ms with the pool on, against 68 ms of GPU busy in the trace: it is close to real
  GPU time now. What is left to win is overlap (rows 2 and 6), not the wait itself.
- **(b) 80 µs per dispatch bind.** Title-thread time. The frame does not wait for it at 4–5k draws (gap 8.6 ms).
  Part of it was the fault inside the bind waiting for Wine's lock: per fault 176 → 38 µs.
- **(c) The 30k slot remakes.** Untouched here. They are `sync heaps`, which this change made the largest prepare
  item (row 2 takes it off the chain, row 9 removes it).
- **(d) One thread?** Yes, the submitting thread (210 of 225 ms with the pool on). But a good part of its
  `deferred` was other threads' allocations, through a lock nobody was timing.

## 3. What was built (`7de6cb21`, +434/−10 in 3 files)

- **`list.rs`: `VICTORY_UPLOAD_POOL`** (`1`, or `abK` with the draw-cost A/B schedule; off by default).
  - On, a block let go stays allocated and the next ask of its size takes it. Blocks are whole 64 KiB units,
    which is the address space a `VirtualAlloc2` takes anyway. At most 256 MiB are kept; blocks over 4 MiB are
    never kept. Blocks made while the switch is off are freed as before, whenever they go, so an `abK` control
    stage is the old path.
  - Each ask still registers a title buffer of its own (`shadow::register`) and each release unregisters it, so
    the host copies see what they saw before.
- **`watch.rs`: `title_memory_recycled(at, len, clear)`.** A freed block loses its guards with its pages. A kept
  block would keep the read-only pages a copy's take left, and its next owner's first store would fault on a page
  nobody tracks. So the release opens and forgets the guards exactly as `title_memory_remapped` does, then clears
  the block (blocks are handed out zeroed) under the guard lock held alone, before any take can guard it again.
- **`drawcost.rs`: a ` | list-memory:` section**, in every stage: `upload-asked`, `upload-pooled`, `upload-made`,
  `upload-make-ms`, `upload-let-go`, `upload-kept`, `upload-freed`, `upload-free-ms`, `upload-forget-ms`,
  `upload-clear-ms`. Each field is named once in the line; it sits after the gather section, so the lanes'
  first-match readers are unaffected.
- **Off:** `Upload::new` and `Drop` do what they did (one `VirtualAlloc2` of the bytes asked, `title_memory_remapped`,
  `VirtualFree`). The additions on that path are the counters (one relaxed load while the profile is off) and one
  atomic add per allocation.

## 4. Verification

Builds and suites ran outside the slot (`lights2/vmlock/prebuild.sh`), frozen while any game or another lane's
build ran. Target `mactrack2/targets/vmlock` (an APFS clone of main's `target/`), prefix of its own.

| Check | Result | Log (`lights2/vmlock/`) |
|---|---|---|
| Native `victory-gpu` drawcost tests | ok, 7 passed | `v2-t-native-drawcost.log` |
| Wine focus (`list:: watch:: drawcost::`), switch off | 64 passed, the 1 known failure | `v2-t-gpu-focus-off.log` |
| Same, `VICTORY_DRAWCOST=1 VICTORY_UPLOAD_POOL=1` | 64 passed, the 1 known failure | `v2-t-gpu-focus-on.log` |
| Full Wine `victory-gpu`, switch off | **597 passed, 1 failed, 23 ignored** | `v2-t-gpu-off.log` |
| Full, `VICTORY_DRAWCOST=1 VICTORY_UPLOAD_POOL=1` | **597 passed, the same 1, 23 ignored** | `v2-t-gpu-on.log` |
| nodiag `cargo check -p victory` | pass | `v2-check-nodiag.log` |
| Release build (diagnostics) | pass, `2d887bb7…`; switch, section, clamp and gather form present | `v2-build.log` |

- The one failure is `list::tests::unordered_access_clears_have_the_same_slots_in_both_layouts`, which fails on main.
- 597 is main's 593 plus four new tests:
  - `list::tests::list_upload_memory_is_allocated_each_time_unless_the_pool_is_asked_for`: off by default; each
    block is the bytes asked for, zeroed, an allocation of its own, and nothing is kept.
  - `list::tests::kept_list_upload_memory_comes_back_cleared_and_open`: a block a copy took and guarded comes back
    at the same address, zeroed, writable, with no allocation; the copy that still holds it takes it again and
    sees the next owner's store; another size is another block; a block over 4 MiB is not kept.
  - `watch::tests::memory_handed_out_again_is_open_cleared_and_changed`.
  - `drawcost::tests::the_list_memory_section_names_its_fields_once`.
- The first run (`v1`) stopped at a crash in my new test, before any boot: the test reset a list it had not
  closed, which the host treats as fatal (`host::fail` aborts silently in tests, exit status 9). Fixed in the test
  (`close_and_reset`); the pool code did not change.

## 5. The A/B boot (`vm-ab-1`, 17:22:59–17:33:01Z)

- **Setup.** One boot, `VICTORY_DRAWCOST_AB=30 VICTORY_DRAWCOST_STAGES=2 VICTORY_UPLOAD_POOL=ab1`: 30-frame
  periods alternate control and pool through the same scenes. play7 route, 600 s, full recipe, seed
  `lights2/seed-ab` with translator key `57990ba95a01fcc1` (2,944 cached, 354 fresh; compiles done at world+5 s).
  Driver `lights2/drive-vmlock.py` (owner `opus-vmlock`), runner `lights2/run-vmlock.sh`.
- **Health.** rc 0, stopped by the driver at frame 4987 (world+2074), no dump, 0 panics, 0 device removals, reaper
  ok. Peak GPU 10.13 GiB, peak wired 11.88 GiB. Dropped draws 20 + 19 a frame, as in control boots.
- **One warning is mine:** `still waiting for the host GPU seconds=1` at 17:31:56.2 is the second of my two
  `sample` captures stopping the process (17:31:55–56). It completed; the control boots have none.
- **Picture.** Screen captures fail in this session (permission), so the only world frame is the game's own
  `shots/vm-ab-1/frame-4096.png`, which falls in a **control** period and is correct. No frame of a pool period was
  seen. The pool changes no byte the GPU reads (the tests pin zeroing and tracking), but that is an argument, not
  a picture.
- **Counters in the control stages** (medians, 25 deep periods): 49.3 blocks asked a frame, 49.3 `VirtualAlloc2`
  calls at **1.62 ms each (79.4 ms a frame)**, 47.6 `VirtualFree` at 109 µs, 3.1 ms forgetting guards. In pool
  stages: 49.3 of 49.3 asks answered by kept blocks, 0.0 ms.
- **Data.** `logs/vm-ab-1.log`; `lights2/vmlock-ab.py LOG --min-draws N` (deep periods, stage medians, adjacent
  pairs, the control's fit); saved outputs `lights2/vmlock/vm-ab-1.analysis.txt` (≥3,000 draws) and
  `vm-ab-1.analysis-4000.txt` (24 pairs: frame −41.1 ms, 20/24).
- **Two late samples** (`vm-ab-1-sample-stage{0,1}.txt`, one second each, 110 and 144 samples a thread): too short
  to catch an allocation burst, so they add little. They do show what still takes the lock with the pool on:
  thread stacks, section mappings and file reads (row 3).

## 6. What this changes for other lanes

- **Every A/B measured so far had this lock in both arms.** Deltas of switches that move work between threads
  (`RETIRE_LATE`, `SYNC_NOWAIT`, `PROTECT_REST`, wide refresh) may read differently with the lock free: several
  "no gain, the wait moved" verdicts were made while refresh threads spent 84 of ~100 active samples on it.
- **"Per-draw cost grows over a run"** fits this too: the search is longer the more is mapped above 4 GiB. Not
  shown here (one 600 s boot); a long session with the switch on would settle it.
- **Recipe.** `VICTORY_UPLOAD_POOL=1` is a candidate. One default-on confirmation boot with a frame of a pool
  period captured should come first, then the merge is the orchestrator's call.

## 7. Next, in order

1. Confirmation boot of `VICTORY_UPLOAD_POOL=1` with a working capture; then stack the peer's `SUBMIT_AHEAD` on it.
2. `sync heaps` (66 ms, of which the round wait): the peer lane's switch, re-measured on top of the pool.
3. The lock's other holders (row 3): cache `GetDiskFreeSpace*`; count thread creations per frame.
4. A 5-second `sample` in a deep scene of any new boot before ranking further: it is the one tool that sees locks
   that are not ours (`lights2/vmlock/sample-tools/lockwait.py FILE`).

## Lane notes

- Slot: claimed once as `opus-vmlock`, 17:22:55–17:33:01Z, for the boot only. No build or suite ran under the
  slot or during a game, except three short runs of my one failing test (17:10–17:12Z, the first minutes of the
  peer's `br-ab`, before its world loaded) to find the abort.
- Cleanup: `targets/vmlock`, the boot's cache and the test prefix are deleted; the pinned exe, logs, samples,
  scripts and analysis outputs stay.
- `PAUSED.md` (2026-11-27) still sits in the scratch root; lanes have booted all day and the brief asked for this boot.
