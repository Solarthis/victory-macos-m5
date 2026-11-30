# Dispatches per frame: census and merge (dispatch lane)

Lane `opus-dispatch`, worktree `mactrack2/src/VIctory-macOS-dispatch`, branch `dispatch` (`3e16c855`, from main `34cb9673`). The branch is not merged or pushed. Boot `dsp-1`, 2026-11-28 13:18-13:33Z.

## Bottom line

1. **There are about 3,250 title dispatches a frame, not 10,000.** The comptime capture logged 300,063 spans in 30 s, which is 10,000 a *second*. The drawcost lines of that run, and the census here, show about **2,300 direct and 940 indirect** compute dispatches per frame at about 4,500 draws. A further **~430** ray dispatches a frame are skipped (`VICTORY_RT_MISS`). Our own indirect-argument clamps add about **1,880 one-group dispatches** a frame on top (see the last section).
2. **The host cost is our bind, not the D3D12 call.** The `Dispatch`/`ExecuteIndirect` call into D3DMetal costs 0.65 us. Binding a dispatch costs **80 us** of title-thread time (`disp-prep` 282 ms/frame, summed over threads, for 3,250 dispatches). Most of that is descriptor table mirroring.
3. **Nothing on the title side collapses into fewer dispatches.**
   - **Every** compute program dispatched reads its group id: 0 programs are group-id-free, so no group counts can be added up.
   - **0** dispatches repeat the state of the dispatch before them.
   - 53 % follow a dispatch of the same pipeline, and 21 % of those also have the same tables and descriptors, but always with other root constants.
   - All 940 indirect dispatches are one record with no count buffer.
4. **`VICTORY_DISPATCH_MERGE=1` works, but saves about 1 ms a frame.**
   - It merged **700 dispatches a frame**, all by reusing the tables of the dispatch before.
   - Those dispatches were already cheap: binding them took 3.6 us and 6.6 us, and now takes 2.4 us and 2.8 us.
   - Paired frame time changed by **-6.0 ms (median), and the merge arm was faster in only 9 of 17 pairs**. That is noise.
   - Picture and stability were unchanged. **Keep it off by default**; it is not worth a recipe slot.
5. **Where the dispatch cost actually is:**
   - **Programs whose tables change on every dispatch.** `512416d975ace48b` takes **154 us per bind × ~185 a frame = 29 ms/frame**. `7de0f9db96ddd295` takes 68 us × 114. The ten largest programs in each period account for only 23 % of `disp-prep`; the rest is spread over ~640 programs. This is the mirror/`shadow::exact` prepare path, which the exact lane is on.
   - **Our clamps.** Every hoisted clamp is its own `Dispatch(1,1,1)` plus a UAV barrier in the prelude: ~960 a frame. Indirect dispatches are excluded from clamp windows, which leaves ~800 single inline clamp passes a frame. Both run inside the submission that the host fence waits for.

## 1. Breakdown (boot dsp-1, 45 periods at 4,000+ draws/frame, medians per frame)

| per frame | stage 0 (merge off) | stage 1 (merge on) |
|---|---:|---:|
| frame ms / draws | 343.3 / 4,457 | 364.8 / 4,573 |
| direct dispatches | 2,315 | 2,290 |
| of 1 group / 2-8 / 9-64 / 65-512 / more | 669 / 612 / 620 / 237 / 146 | 714 / 611 / 610 / 237 / 144 |
| groups in all (direct) | 545,324 | 539,826 |
| of group-id-free programs | 0 | 0 |
| indirect dispatches (all 1 record, 0 counted) | 940 | 937 |
| ray dispatches left out (`VICTORY_RT_MISS`) | 442 | 423 |
| right after a dispatch of the list | 2,038 | 2,001 |
| … same pipeline | 1,719 | 1,697 |
| … same pipeline, heaps, tables, descriptors | 687 | 700 |
| … same state (constants and root views too) | 0 | 0 |
| … summable (same state, group-id-free) | 0 | 0 |
| merged (`VICTORY_DISPATCH_MERGE`) | 0 | 700 (all tables) |
| dispatch bind `disp-prep` ms (per dispatch) | 282.4 (80.5 us) | 271.0 (77.7 us) |
| our clamps: hoisted / inline (windows took) / windows | 977 / 3,815 (3,002) / 91 | 946 / 3,775 (3,008) / 94 |

"Right after" means no other title command came between the two dispatches in the host list: no draw, indirect draw, barrier, sync, copy, clear, query, wait or bottom-of-pipe write.

## 2. Top programs (dsp-1 census, 45 heavy periods)

| program | /frame | groups per dispatch | 1-group % | threads | same pipeline % | same tables % | same state % | bind us |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `6a04b371a8e26853` | 333.8 | 5.7 | 60 | 64x1x1 | 93 | 91 | 0 | 2.7 |
| `512416d975ace48b` | 204.6 | 8.4 | 0 | 32x1x1 | 99 | 0 | 0 | **152.7** |
| `7de0f9db96ddd295` | 132.9 | 10.7 | 0 | 4x64x1 | 91 | 0 | 0 | 70.3 |
| `a06ef09446bd6e70` | 106.5 | 15.9 | 0 | 64x1x1 | 82 | 0 | 0 | 37.9 |
| `e30970f1727063fd` | 98.7 | 1.0 | 100 | 32x1x1 | 99 | 99 | 0 | 5.0 |
| `7a38ed7f5205f384` | 95.2 | 74.9 | 0 | 64x1x1 | 93 | 0 | 0 | 48.3 |
| `5e5d98e4ff3a7cf9` | 93.8 | 1.6 | 70 | 32x32x1 | 86 | 0 | 0 | 55.4 |
| `2666062bd7f4c95d` | 91.3 | 29.4 | 0 | 64x1x1 | 86 | 0 | 0 | 32.4 |
| `0709e8356abd9082` | 88.1 | 1.4 | 83 | 8x8x1 | 89 | 0 | 0 | 45.4 |
| `9146291b38ea9ce1` | 69.3 (50.5 indirect, 1 record) | 16.0 | 0 | 64x1x1 | 0 | 0 | 0 | 28.9 |

Every program here reads its group id. Over the comptime capture's 30 s there were 736 programs. The top ten made 33.7 % of the dispatches, 50 programs had 1,000 calls or more, and 373 had fewer than 100. The host call cost 0.36-0.78 us per program (from `metal-comptime/analysis` spans; counts in `lights2/dispatch/comptime-hash-counts.txt`).

## 3. The brief's questions

- **Are most tiny one-group dispatches from one or two programs?** About 690 of the 2,300 direct dispatches a frame have one group. `6a04b371a8e26853` (~200) and `e30970f1727063fd` (~99) make 43 % of them, and the top five programs about 75 %. Each one is a separate state, though: other root constants every time.
- **Do consecutive dispatches on the same pipeline and heap merge into one dispatch with a bigger group count?** No. That needs the same state and a group-id-free program, and both counts are 0. The title passes each dispatch's position in its root constants and reads the group id as well.
- **Are they indirect with counts of 1?** Yes: all 940 indirect dispatches are one record with no count buffer. Each one needs a clamp, and dispatch-kind clamps never join a window (`draw.rs` excludes `kind == DISPATCH`).

## 4. The cut: `VICTORY_DISPATCH_MERGE` (default off)

`State::bind_dispatch` (`crates/victory-gpu/src/draw.rs`) compares each title dispatch, direct or indirect, with the last one bound in the same host list segment:

- **No other command between them.** `HostList::note_command` is bumped by every title call that does not go through the draw state (`list::host_list`), and by draws, mesh dispatches, indirect draws, inline clamp passes and UAV clears. A cut or lost host state also ends the run.
- **No GPU write noted since.** This is the list's write generation, the tracker clamp windows use.
- **The same title pipeline, host pipeline object and heaps**, and the same table addresses for the entries the program reads.
- **The same descriptor records in those slots**: the `[tag, view, generation]` words that `mirror` reads, compared exactly.
- **No fresh tables.** A fresh table's key also covers slots that no entry names.

If the constants and root views are also equal, and the host list still holds the pipeline, root signature and heaps that the last dispatch bound, the dispatch binds nothing (full reuse). This never happened in game. Otherwise only the tables (mirrors and `readable`) are reused, and user data, root views and the rest are bound as before. `VICTORY_DISPATCH_MERGE_TABLES=0` turns that part off. Every dispatch is still recorded with its own group counts, so the GPU sees the same work.

Group counts could only be added up for group-id-free programs (`COMPUTE_PGM_RSRC2` bits 7-9 off, from `pipeline::with_resources`). There are none in this title, so that path is counted (`summable`) but not built.

The census is part of the drawcost line whenever `VICTORY_DRAWCOST=1`; `VICTORY_DISPATCH_CENSUS=0` leaves it out. It covers kinds, group-size classes, how each dispatch follows the one before, merged counts, and the top ten programs with their group sizes, numthreads, group-id use and bind time (`crates/victory-gpu/src/dispatch_census.rs`).

Tests, Wine victory-gpu, `--features diagnostics`, `--test-threads=1`:

- Switches off: **585 passed, 1 failed, 23 ignored**.
- `VICTORY_DISPATCH_MERGE=1` for every test: the same.
- Merge plus `VICTORY_DRAWCOST=1`: the same.

The one failure is `list::tests::unordered_access_clears_have_the_same_slots_in_both_layouts`, which also fails on main. Against the 585-pass reference run (memsync), the only differences are memsync's two branch-only tests and these two new ones:

- `draw::tests::dispatch_merge::dispatches_of_the_same_state_reuse_what_the_last_bound_and_each_runs` drives a GFX10 atomic-add program through eight dispatches. They cover full reuse, tables reuse, and each thing that ends a run (a command, a GPU write, a rewritten slot, lost host state). It checks the sum of every dispatch's adds and that the writes are the same with merge off and on.
- `dispatch_census::tests::a_program_without_group_id_sgprs_is_group_free`.

The non-diagnostics `cargo check -p victory` passes. Logs are in `lights2/dispatch/`.

## 5. A/B boot dsp-1

- **Setup.** Exe `lights2/dispatch/victory.exe` (sha256 `e12fa7fb…`), a diagnostics release of `3e16c855`, named victory.exe so D3DMetal's per-name Metal cache was warm. The play recipe self-check passed 58/58. Seed `lights2/hs-nowait-1/cache` (translator key `57990ba95a01fcc1`, unchanged). Route play7, 900 s. `VICTORY_DRAWCOST_AB=20`, `VICTORY_DRAWCOST_STAGES=2`, `VICTORY_DISPATCH_MERGE=ab1`; the census was on in both stages.
- **Run.** The world loaded at +117 s and compiles finished at world+5 s. Heavy scenes (4,000+ draws) ran from world+497. The driver stopped the game at world+2698 with no crash, no device loss and no dumps. `run.sh` returned 0, the reaper found nothing stuck (2.5 GiB wired), and the slot was released at 13:33:30Z.
- **Paired result.** 17 stage-1 periods were each compared with the stage-0 period just before them, at 4,000+ draws, as medians (means) of the difference:

  | metric | change |
  |---|---:|
  | frame | -6.0 ms (-7.5) |
  | draws | +57 |
  | `disp-prep` | -6.2 ms (-8.3) |
  | submission prepare | -12.0 ms (-9.7) |
  | fence wait | -1.2 ms (-0.3) |
  | copy-back | -0.4 ms |

  Stage 1 was faster in 9 of 17 pairs. The mechanism explains about 1 ms of title-thread time: `6a04b371` binds took 3.6 → 2.4 us (276 a frame, 90 % reused) and `e30970f1` binds 6.6 → 2.8 us (98 a frame, 99 % reused). The rest is scene noise.
- **Picture.** `shots/dsp-1/t00473.png` (frame 4235, merge on) and `t00478.png` (frame 4247, merge off) show the same cell-door scene, both correct. The flicker-watch counts are the known background.

Files: `lights2/dispatch/analysis.txt` (from `lights2/dispatch/analyze.py logs/dsp-1.log --from-frame 3100`), `logs/dsp-1.log`, `lights2/dispatch/driver-dsp-1.out`, `lights2/dsp-1/`, and `lights2/dispatch/times.txt`.

## 6. Cuts that would change the frame

1. **The binds that cost.** `512416d975ace48b` (154 us per bind, ~185 a frame, 29 ms/frame summed) and `7de0f9db96ddd295` (68 us, ~114 a frame) get new tables on every dispatch. Their time is the mirror slow path: prepare, `shadow::exact` (137-196 ms/frame of exact time in the comptime lines) and the made lock. The exact lane (`shadow::exact` caller split) is the place for that work.
2. **Hoisted clamps as one pass.**
   - `indirect.rs` records each hoisted clamp as `Dispatch(1,1,1)` with a UAV barrier between them, about 960 a frame in preludes.
   - A gather pass would take one dispatch per prelude. It would walk a table of (source, destination, kind, stride, records, count) in order and charge the budget as now.
   - That removes about 900 dispatches and 900 barriers a frame from work the host fence waits on.
   - It needs a clamp shader mode, so the translator key does not change, but `dxc-d3dmetal` must rebuild the clamp.
3. **Clamp windows for indirect dispatches.** Dispatch records are 12 bytes like mesh records, but `kind == DISPATCH` is excluded from windows. About 800 single inline clamp passes a frame remain, each with two UAV barriers and our own pipeline and root signature. That also makes the next title dispatch bind its own again.

PAUSED.md (2026-11-27) still sits in the scratch root. I treated it as stale: the orchestrator asked for this boot, and lanes have booted all through 11-28 (nopr-1, the Metal traces, heapsync).
