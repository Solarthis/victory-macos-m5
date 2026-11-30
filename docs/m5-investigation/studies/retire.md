# Retire lane: `VICTORY_RETIRE_LATE` (ledger Delta 3), 2026-11-28

**Verdict: keep it OFF by default.** It works: no hang, no lost submission, no crash or device-lost in the boot. But it
hid only **≈12 ms/frame** (5–15) in mid scenes. The ledger predicted 42 ms mid and 61 + 14 ms late. The late scene was
not reached, and the world picture was not checked (see §4).

- Branch `retire` @ `82bd6707`, based on main `ac9837a5`, pushed to `privbackup retire`. Worktree
  `src/VIctory-macOS-retire`.
- Boot exe: `mactrack2/retire/victory-retire.exe`, sha256 `0c2bfdff604c5f3f…`. The release build has diagnostics and
  the precompiled clamp.

## 1. What was built

`crates/victory-gpu/src/{host.rs,queue.rs,drawcost.rs}`, +466/−26.

- **Switch on:**
  - The queue pump hands each part to `Host::execute_late(Vec<Arc<HostList>>)`.
  - Prepare, `ExecuteCommandLists`, `Signal`/`SetEventOnCompletion` and the `HEAP_SYNC_BEHIND` round start stay on the
    submitting thread, as before.
  - One `victory retire` thread then does the rest, under the submission lock:
    - the `wait_for`;
    - the mark, split-mark and device-lost checks (`lost`);
    - the copy-back tail;
    - the bottom-of-pipe writes;
    - the list recycling.
  - The copy-back tail is unchanged. It was moved verbatim into `Host::finish`.
- **Hand-off:**
  - `retiring` is set under `submitted` before the lock is let go.
  - The retire thread takes the plain lock, clears `retiring` under that lock, and does a Condvar `notify_all`.
  - The clearing sits in a drop guard, so it happens even if the work panics.
  - `MutexGuard` is `!Send`, which is why the lock is not handed over directly.
- **Who waits for retire to finish:**
  - The next `Host::execute`, after taking the lock and before `evict_unused` and prepare. This covers every internal
    synchronous caller too.
  - `Host::quiet`.
  - `Host::wait_retired`, called:
    - by the pump's `signal` closure before a title fence moves;
    - by the queue's unheld `Signal` fast path. This path matters: once a queue's work has been pumped,
      `holds_work` is false, so without the wait the fence would move before copy-back;
    - by `PresentX`, after its `pump_held(Present)`.
- **Run whole, as before:**
  - submissions with more than one native group (`VICTORY_GPU_TIMING`);
  - submissions listed for a capture.
- **Upload list:** the retire thread reads it through a pointer into its static holder. Only the next submission's
  `bindless::uploads` resets it, and that happens after it has settled.
- **Switch off:**
  - The pump closure, `execute` and `quiet` take the old code.
  - No thread is spawned: the thread is created lazily, only on the first eligible late hand-off.
  - Nothing is reordered.
  - The only change on the default path is the `finish` extraction, which is pure code motion. In `cfg(test)` builds,
    the lock is always "settle-checked"; this is a no-op while nothing is retiring.
- **drawcost:** the line appends `, retire wait X` only when the switch is on. This is the time the title's threads
  waited for retire. `submit` then still sums wait and copy-back, but these now run on the retire thread.
- **Invariants:**

  | Invariant | How it is kept |
  |---|---|
  | `HEAP_SYNC_BEHIND` | The round still begins right after the last `ExecuteCommandLists`. The next submission settles, then waits for the round. |
  | `JOIN_QUEUES`, `COALESCE_SUBMIT` | The pump order is unchanged, and each part settles before its prepare. |
  | `evict_unused` | Still runs only after the last submission has run. |
  | Device-lost handling | Stays with the wait. |

## 2. Tests (victory-hle green)

- **New tests** in `host::marks`:
  - `retire_late_is_off_by_default_and_a_submission_runs_whole` pins the off path:
    - the switch is off unless set;
    - nothing is handed to the retire thread;
    - after-work runs on the submitting thread under the lock;
    - the bottom-of-pipe write has landed before `execute` returns.
  - `a_late_submission_retires_before_the_next_holder_sees_it` checks the on path:
    - `execute_late` returns before the copy-back. The after-work blocks until the test thread is back;
    - the copy-back runs on the retire thread as the lock's holder;
    - the lock (`quiet`), the next `execute` (order [1, 2]) and `wait_retired` each see the submission retired.
- **finish-lights2 commands:**

  | Command | Result |
  |---|---|
  | `victory-hle --features diagnostics -- xmem:: dstorage:: --test-threads=1` | **ok, 42/42** |
  | `cargo check -p victory` (no diagnostics, gnullvm) | PASS |
  | Release build with diagnostics | PASS; the exe contains `VICTORY_RETIRE_LATE` and the precompiled clamp string |

- **Full `victory-gpu` suite under Wine:**
  - plain, run 3 times: 551 passed, 1 failed each time;
  - with diagnostics: 569 passed, 1 failed.
  - The only failure every time is `list::tests::unordered_access_clears_have_the_same_slots_in_both_layouts`. It is
    already in `run-lights2.sh` `KNOWN` and fails on the lights2 baseline too.
- Logs: `lights2/retire-t-*.log`, `retire-check-nodiag.log`, `retire-build.log`.

## 3. Expected saving (ledger arithmetic)

| Scene | Ledger saving |
|---|---|
| Late | fence 67.0 × 10.3/11.3 = **61.1** plus copy-back 15.6 × 10.3/11.3 = **14.2**, ≈ **75 ms/frame** |
| Mid | gap-bound **42.0** (+ part of the copy-back) |

The same arithmetic on today's control (trim-1, below):

- mid window (3–5k draws): frame 330.1, wait 86.1, copy-back 14.0, gap only 34.4 ms over 12 submissions;
- so the saving is **≤ 34.4 × 11/12 ≈ 31.5 ms/frame**.

## 4. Measured (ret-late-1, one boot)

- **Setup:**
  - Driver `retire/drive-retire.py`: lights2's driver with owner `ret-late` and its own hold/cmd files.
  - Same play7 route, 600 s, seed `lights2/seed-ab`, `5k6/seed-data`.
  - The same extras as trim-1 (`TEXTURE_TRIM=1 TEXTURE_WORKERS=8`). **Both extras are no-ops.** They lack the
    `VICTORY_` prefix, and the code reads `VICTORY_TEXTURE_TRIM` / `VICTORY_TEXTURE_WORKERS`. trim-1 and ret-late-1 are
    therefore both recipe-default arms; mine differs only by `VICTORY_RETIRE_LATE=1` and exe `ac9837a5+retire` against
    the deployed exe. The lights2 lane should know its trim-1 arm did not test what it meant to.
- **Comparator:** trim-1 is the lights2 lane's boot at 06:29Z, same day and route. It was not a boot I made, so no second
  control boot was spent.
- **Result:**
  - Ran 600 s and was stopped by the driver at frame 7079, world+768.
  - rc=0; no dumps; reaper ok; slot released.
  - 0 panics, 0 device-removed, 0 lost or mark misses, 0 "still waiting for the host GPU", 0 safety valves. trim-1 has
    the same zeros.
- **Contamination — the boot was not alone:**
  - The **`acc-trt-1` game booted at 06:45:45Z, 40 s after I claimed `slot.lock`, and ran until 06:49:46Z.** Its
    `logs/acc-trt-1.*` files show this. It was not my lane.
  - `descpic` ran a release build at ~06:52Z.
  - Load average was 25–40, against 6–11 in trim-1.
  - The world started at +280 s, against +124 s in trim-1. This was a long pre-world phase at 24–30 fps.
  - Only the periods from 06:52:58Z on (world+350…710) are used below.
- **Clean periods, ret-late-1.** Overlap = wait + copy-back − retire wait. That is the part of the GPU wait and
  copy-back that no title thread waited for.

  | World+ | Frame ms | Draws | Prepare | Wait | Copy-back | Retire wait | **Overlap** |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | 350 | 251.5 | 4,559 | 151.6 | 79.3 | 13.0 | 82.6 | **9.7** |
  | 410 | 256.9 | 4,646 | 155.6 | 78.0 | 12.9 | 79.8 | **11.1** |
  | 470 | 254.7 | 4,496 | 158.8 | 74.7 | 12.6 | 82.3 | **5.0** |
  | 530 | 283.1 | 4,436 | 167.9 | 87.8 | 13.5 | 89.1 | **12.2** |
  | 590 | 381.5 | 4,541 | 217.9 | 97.9 | 14.4 | 97.1 | **15.2** |
  | 650 | 331.3 | 5,068 | 192.3 | 98.5 | 13.9 | 99.9 | **12.5** |
  | 710 | 299.8 | 4,195 | 176.3 | 88.7 | 13.2 | 89.8 | **12.1** |

  - **The direct saving is ≈12 ms/frame (median; range 5–15), about 4 % of the frame.** This is the measured number to
    use.
  - Frame-time medians against trim-1 at matched offsets (world+344…704): **283.1 vs 330.1 ms (−47 ms)**. Most of that
    difference is in prepare (median 167.9 vs 190.8) and in 10–11 against 11–12 submissions a frame, not in the wait.
    With one cross-boot comparison and a contaminated early phase, I do **not** attribute the −47 ms to this switch.
- **Why the overlap is small:** the submitting chain's idle time (the ledger's "gap") is not spread across the 11
  submissions. It mostly comes as one lump a frame, while the pump waits for the title's next frame of lists. The retire
  thread can hide only the one submission in flight at that moment (≈ one wait + copy-back, 8–10 ms). Between
  submissions inside a frame, the next part is already held, so the next `execute` settles at once.
- **Not measured:**
  - **The late scene** (≥5k draws, robbery tutorial ≥ world+3,900): the ledger's 61–75 ms case. Its gap of 278 ms comes
    mostly from recording threads and may be spread more evenly, so it could do better than mid. Unproven.
  - **The world picture.** Every driver screen capture failed ("could not create image from window", 126 of 126). This
    is most likely screen-recording permission for this session. Only the game's power-of-two frame dumps exist, and
    those are all pre-world for this boot.

## 5. Should it default on? No, not now

1. The measured gain is ≈12 ms/frame at mid, a fraction of the 42–75 ms projected.
2. The late case and the picture are unverified.
3. Copy-back now runs while the submitting title thread runs on. The ledger flagged guard-table and `PROTECT_OWN`
   ordering for the copy lane, and nobody has reviewed that yet. `copywall.md` does not exist. The `copywall` branch
   (`91a411d1`) adds `u.release_worker()` right after the group loop of `Host::execute`. When the two branches merge,
   that call must move into `Host::retire`, before `finish`, for the late path. Otherwise worker staging chunks go back
   before the fence.

**Next, if this lane continues:**
- a late-scene A/B pair on one exe, `VICTORY_RETIRE_LATE=0` and `=1`, with working captures, run alone;
- review of the copy-back ordering by the copy lane.

**The bigger lever** is in the same data: wait (80–100 ms) still sits serially behind prepare (150–220 ms) on every
submission. Overlapping prepare(k+1) with GPU(k) would need per-submission snapshot state, which `submitted` serializes
today. That is a design change, not a switch.
