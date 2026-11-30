# Early submit of held segments: design study (read-only, main `f82360fb`)

**Verdict:** **No, not as asked.** Host queue order only covers the GPU side. Most of what prepare does runs on the CPU against title memory and per-copy shadow state, and it assumes the predecessor has been copied back. The retire thread also holds the submission lock for the whole GPU wait. A **conservative, plan-gated, two-in-flight version** is possible behind `VICTORY_EARLY_SUBMIT=abK`. It is one worker's job, but a large one. Do the small step 0 first. The paths below are relative to `crates/victory-gpu/src`.

## 1. What the title waits on (heavy windows, `inline-cbv-control.log:28662–38611`, 500 frames)
- **Waits.** These are `Wait32/64BitValueX` → `hold::ValueWait` (`list.rs:241–264`). They are held in the per-queue FIFO (`hold.rs:204–283`), released when `holds(read)` is true on title memory.
- **Who writes the value.** A predecessor's `Write32/64BitValueBottomOfPipeX` (`list.rs:2117–2131`). That call stores nothing on the GPU. It is a CPU store listed in `Deferred.writes` (`host.rs:4330`), which `finish` makes on the retire thread after the GPU fence, copy-back, texture backs and `after` work (`host.rs:3011–3016`). **The writer's address and value are known as soon as its list closes.**
- **What the wait protects.** It holds the successor's whole prepare until the predecessor's GPU output is in title memory. That covers refreshes, title copies and snapshots, not only GPU ordering.
- **Kinds seen.** All of them are `cmp 7` (GREATER_EQUAL), with the value at reference−1 (e.g. `0x14957f990 ≥ 0xd4d, is 3404`). These are per-frame counters at `0x14957f9xx/faxx/fbxx`:

| Per frame (mean) | Count |
|---|---:|
| Segments that waited, then released | 14.0 |
| Released by the fence callback (`retired_one` → pump) | 6.17 |
| Released by the 2 ms timer | 7.40 |
| Released by submission / signal / wait / present | 0.28 / 0.16 / 0 / 0 |
| Heads blocked at Present | 5.0 (mean age 104 ms; ~47 items behind them) |
| Breakdown of those 5 | compute `…f900` 2.95, compute `…fa00` 1.17, direct `…fa00` 0.72, compute `…fb00` 0.26, a FenceWait/Signal head 0.38 |
| Held-work context | 209.6 segments, 18 title submissions, 8.0 pieces (JOIN_QUEUES joins 6) |

- **Timer releases are mostly our own latency.** `retired_one` pumps only if a deferred fence move ran (`host.rs:2249–2263`). A head released by the bottom-of-pipe write alone waits up to 2 ms for the timer (`queue.rs:124–132`).
- **What the log cannot tell.** It does not say whether the writer was already handed over or queued when its waiter blocked. Counter C1 below answers that.

## 2. Prepare inputs that need the predecessor retired and copied back
Each row gives whether the held segments use it, and the cheap conservative check before falling back to today's path.

| Input | Hazard if prepared early | Check (fall back when it fails) |
|---|---|---|
| **Submission lock + `settle`** (`host.rs:2196–2202`, 6990–6994) | The retire thread holds the lock across `wait_for`, so nothing can prepare beside the GPU | Structural; needs change (a) |
| **`Mark` (one list, one upload word)** (`host.rs:144–203`) | `arm(N+1)` while N runs makes N's mark copy N+1's number. `saw(N)` then fails and `lost()` fires | Structural; keep two marks. Never fall back to one shared mark |
| **`Step::Refresh/Heap/Slot` → `Batch::add` → `Shadow::update`** (`host.rs:4989`, `shadow.rs:1380–1436`) | Under `pending` (busy) ranges, `update` copies title bytes into the host copy, over N's GPU output. Outside them it reads stale title memory where N's copy-back has not landed. If a range covers a word N's bottom-of-pipe write stores, the host copy misses the new value | Plan pass: list every range read-only (`bindless::refresh` / `slot_ranges` only call back, `bindless.rs:704–768`). Reject on overlap with N's `GpuWrite` set or any shadow's `pending`, and on any range covering an address in N's `writes`. Used in every world submission: 22k refresh + 48k slot steps/frame |
| **`Step::GpuWrite` → `Shadow::writing`** (`shadow.rs:999`) | `pending` is a `HashSet<(a,b)>` (`shadow.rs:168`). If N+1 declares the same range, N's `copy_back` removes it (`:1156`) while N+1 still writes, and copies N+1's partial bytes back. Snapshots and marked-page arming are per copy | Reject if any range overlaps N's pending set; for marked writes, compare at 64 KiB page grain. 2.3k/frame. The world re-declares the same big ranges, so expect many rejects |
| **`Step::Copy/Move/Fill`** (`host.rs:4612–4640`) | These are title GPU copies done on the CPU at prepare: a stale source, or a destination that N's copy-back overwrites later | v1: reject any segment that has them. They are among the ~507 "other" steps/frame |
| **`Step::Host`, `Step::Memory`, `remake_unordered`** | Opaque work, page tables, remakes of null UAV views | v1: reject |
| **`Step::Texture` / `bindless::uploads`**, texture backs | One upload list holder, reused after retire (`host.rs:2627`). `texback::land` happens at N's retire | v1: reject when uploads are needed. Uploads cost 8.7 ms/frame |
| **`evict_unused`** (`host.rs:2219`) | "The last submission has run": it could evict textures N is using | Skip it in the early path; the next normal prepare runs it |
| **`memory::withholding`**, the `missed` checks | Decided by N's `finish`, and they only affect N+1's copy-back | Safe, since `finish` stays in order |
| **Indirect budget/args, counters, query readbacks** | GPU memory, ordered on the GPU by the single host queue. `flicker::log_budgets` is read at `finish` | Safe if (b) below holds |
| **Heap record sync** | Already done ahead by `SUBMIT_AHEAD`, measured safe | None |

**What the logs say about held segments:** `drawcost`/held lines aggregate per frame (`steps: refresh/slot/gpu-write/other`), never per held segment. Whether held segments hit these rows is **unknown**. Counters C2–C3 answer it.

## 3. Minimal reversible design: `VICTORY_EARLY_SUBMIT` (`1` | `abK`, `drawcost::Experiment`; it requires `SUBMIT_AHEAD`)
**(a) Retire thread** (`host.rs:6965–7010`, `retire` at `:2763`). It waits on the fence **without** the submission lock, then locks only for `finish`. Replace `retiring: bool` with `in_flight: AtomicU32` and a `phase` per job (Sent → CopyingBack). `settle` keeps today's meaning, "none in flight", for every normal taker. Jobs stay on the FIFO mpsc, so copy-back, bottom-of-pipe writes, `when_retired` work and `retired_one` all stay in hand-over order. **That is how the order in which title-visible values and fences are published is kept.**

**(b) Marks.** Use `[Mark; 2]`, picked by `submitted & 1`. Early submit is allowed only if there are no split marks (`native_boundaries.is_empty()`) and `groups.len()==1`.

**(c) Prediction** (`hold.rs`). Add `World.predict: &dyn Fn(u64,u8) -> Option<u64>`, built from the `writes` of handed jobs still in flight. Only `Written::Value` counts, and the last write in hand-over order wins; timestamps predict nothing. A head whose unmet waits are all true under `predict` is returned as `Early(piece)`, not run, only if its writer is **in flight** (already sent to the host). v1 skips writers that are still held. FenceWait/Signal items keep their place; a Signal behind an early piece goes through `when_retired` as now.

**(d) Early path in `Host::execute_with`** (with `late`, `in_flight==1`, predecessor phase Sent):
1. Off-lock **plan** over the piece's `deferred().copies`:
   - allowed kinds are Refresh, Slot, Heap and GpuWrite only;
   - collect ranges read-only;
   - check them against a `WriteSet` that N's `Retire` job carries (its GpuWrite ranges, `writes` addresses, texback targets, whether it had `after`/Memory work). N with `after` work → reject.
2. Take the lock. Re-check `phase==Sent` and that the pending sets are unchanged (`Shadow` gets a `pending_epoch` counter). Skip evict and uploads, run prepare as today, send, and hand over job N+1.
3. On any reject or a lost race, send nothing early. The piece goes back to the FIFO head unchanged and runs on today's path once the value lands. Nothing is half-done, because the plan has no side effects.

**(e) Ordering and locking rules.**
- Lock order is HELD → submission lock. The pump never holds the submission lock while it takes HELD.
- At most 2 in flight.
- N's `finish` may wait for N+1's prepare (bounded by one prepare). Count it as C6.

**Tests.**
- `hold`: prediction is last-write-wins, timestamps are refused, every comparison, writer held vs in flight, a signal behind an early piece.
- `host::marks`: a two-in-flight mark pair, and publication order of writes and `when_retired` across early jobs.
- One rejection test for each plan reject reason.
- A Wine/D3DMetal GPU-order test: a UAV write in N read by N+1, sent before N's fence. **This test is the gate for (b)'s safety assumption.**
- Existing suite with the switch forced.

**Size:** ~500–700 lines with tests, about 3–4 days for one worker. **Riskiest step:** (a), taking the fence wait out of the lock. `retire`/`lost`/`release_retired` assume they own the lock throughout, and the last `RETIRE_LATE` hang came from exactly this hand-over (`6568985f`).

## 4. Expected saving and the counters that decide it
- **Per submission:** prepare ≈ 10.4 ms, fence ≈ 8.5 ms, copy-back ≈ 1.7 ms. An eligible submission hides about min(P_i, F_{i−1}) ≈ **up to ~8 ms**.
- **Bounds:** the ceiling, if all ~9 submissions overlapped, is ~95–100 ms/frame, bounded by GPU busy 70–80 ms and the 94 ms CPU chain. With the v1 rejects (GpuWrite overlap and uploads are likely common), I expect **2–4 eligible submissions a frame → −10 to −30 ms/frame**, less any C6 delay. This is an engineering estimate, not a measurement.
- **Step 0, separate and tiny (~10 lines):** call `pump_held_if_free(Fence)` after the bottom-of-pipe writes in `retired_one` every time, not only when `ran`. That removes the timer's latency on 7.4 releases/frame: **about 0–7 ms**, and it makes C1 cleaner. Ship it first behind `abK`.

**Counters** (one drawcost section, per stage):
- C1: blocked heads per frame whose waits are predicted by an in-flight writer, vs by a held writer, vs by none.
- C2: plan rejects by reason (copy/move/fill, host, memory, texture/upload, gpuwrite-overlap, refresh-busy, refresh-covers-written-word, after-work, raced).
- C3: early sent per frame.
- C4: early prepare ms.
- C5: hidden ms = overlap of early prepare with the predecessor's Sent phase.
- C6: copy-back lock wait caused by an early prepare.
- C7: mark mismatches (**must be 0**).
- Plus the existing frame ms, fence wait, released-by vector, and flicker null-reads per stage.

**Kill it if:**
- C1 "in flight" < 2 per frame (the writer usually is not queued yet), or
- C3 < 1.5 per frame, or
- paired 4k+ frame gain < 5 ms, or
- any C7, or flicker null-reads rise in the on-stage.

## 5. If C1/C2 kill it
The next best CPU-chain changes are:
- **Step 0** (pump at publication, ~10 lines, 0–7 ms).
- **`VICTORY_HELD_PREPARE`** from `critical-path.md`: a read-only slot plan for the blocked head, reusing this design's plan pass. About 1–2 days, 0–5 ms.
- **Per-submission `pending`** (a multiset keyed by submission). This removes the largest reject class and is the prerequisite for any wider overlap. About 2 days.
