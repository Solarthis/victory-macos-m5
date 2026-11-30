# copywall: the three texture-copy switches landed one at a time, default-off

Lane `copywall`, worktree `mactrack2/src/VIctory-macOS-copywall`, branch `copywall` from main `30a8ad2a`,
pushed to `privbackup copywall` (2026-11-28 ~06:4xZ). No boot was run (the boot lane owns the slot;
an opus-lights2 A/B boot held it for most of the lane).

## Commits (one per switch)

| Commit | Switch | Default |
|---|---|---|
| `8b80031b` | `VICTORY_DIRTY_ROWS=1` | **off** |
| `91a411d1` | `VICTORY_HEAP_WORKER=1` | **off** |
| (already on main) | `VICTORY_UNMAPPED_SPLIT` | **on** (`d46669dd`) |

`grep -c -a` proof, exe `target/x86_64-pc-windows-gnullvm/release/victory.exe`
(sha256 `cc55b8d2…` at `91a411d1`): `VICTORY_DIRTY_ROWS 1`, `VICTORY_HEAP_WORKER 2`,
`VICTORY_UNMAPPED_SPLIT 1`.

**UNMAPPED_SPLIT was already merged on main** — `d46669dd` ("split unmapped texture pages in tracked
staging refresh (#415)", cherry-picked from `46c23ca3`) is an ancestor of `30a8ad2a` and its
`take_split`/`last.unmapped`/`TrackedSubresource` machinery runs unconditionally. I did not re-land it.
To make it A/B-able anyway, the DIRTY_ROWS commit adds the env gate: `VICTORY_UNMAPPED_SPLIT=0` opts
out; unset (and `=1`) keeps main's behavior, so the deployed default is unchanged.

## Why the combined fork crashed

Evidence, in order:

1. **halfwave50's WHATS-NEW at `bbeab5a9`** (the fork carrying all three, halfwave50/main-mac
   `cafa08bf`): "`VICTORY_UNMAPPED_SPLIT`, `VICTORY_DIRTY_ROWS` and `VICTORY_HEAP_WORKER` together:
   the game crashed in both runs, about 3 minutes in. They are being tried one at a time."
2. **halfwave50's later WHATS-NEW at `eec195d`** (same fork, after one-at-a-time runs): "…the game
   crashed in both runs, about 3 minutes in. **One run on the default settings later crashed at the
   same place, so it is a rare crash that was already there.** Alone, `VICTORY_DIRTY_ROWS=1` was
   faster once and then slower in repeats (3.19 against 3.44 fps); it stays off."
3. No local log of that combined run exists. The `combined-play-1/2/3` logs in `mactrack2/logs` are a
   different combined fork (the corruptcause lane): the title's GC meeting overwritten objects at
   `victory-image…dll+0x558f1ea` (read `0x3f49374c00000008`, float header) — a pre-existing crash
   signature, and the same kind of "rare crash that was already there".

**Root cause: not a switch interaction.** Upstream's own follow-up ran the same crash site with all
three switches off. Code review of the three as they sit on `copywall` finds the shared invariants
intact, so nothing needed repairing and no switch was dropped:

- **Mapping state (`last.unmapped`)** lives under `Staging::last`'s mutex; only `take_split`'s own
  result inserts pages as unmapped and clears them when it reports them mapped again
  (`texture.rs::refresh_now` / `refresh_for_worker`). A reader never holds a stale base: reads go
  through `copy_mapped`'s kernel-copy fallback, which re-checks and zero-fills holes.
- **Gen/slot reuse**: the worker never shows a slot itself — `Host::execute` records the upload copy
  ahead of the title's lists and only then publishes (`HostHeap::publish`), skipping uploads whose
  slot the title rewrote or whose texture the host/GPU wrote meanwhile (`Staging::invalidate` sets
  `force_refresh`, and the next refresh re-takes the whole memory). Worker staging is a private pool
  (`WORKER_STAGING`) returned only after the submission's fence, so `recycle` can never rewind
  staging still in flight.
- **Ordering**: `Tracked::retry` gives taken pages back when staging fails in the sync path
  (`VICTORY_DIRTY_ROWS`); the worker's own path sets `force_refresh` instead, which re-takes everything
  next pass. The pages are never lost either way.
- One ordering subtlety, not a fault: `refresh_for_worker` ignores `dirty_rows_enabled()` and uploads
  whole subresources, so with `VICTORY_HEAP_WORKER=1` the row-banding saving of `VICTORY_DIRTY_ROWS`
  mostly does not apply (upstream's design too). A/B them separately for that reason as well.

## Per-switch expected saving

Field data (`PAUSED.md`): frames spend 5–10 ms on textures against 256–392 ms on copies; these three
touch only the texture share, so each alone saves little — as the pause notes said.

- `VICTORY_DIRTY_ROWS=1`: one page written into mip 0 of a 4K texture re-read and detiled all 16 MiB;
  the rows path cuts read/detile/copy to the touched rows. Expect single-digit ms on frames with
  large-mip single-page writes. Upstream's own A/B was net-negative on their cell (3.19 vs 3.44 fps),
  so ours must be measured, not assumed.
- `VICTORY_HEAP_WORKER=1`: moves host texture creation, staging, hashing/compare and detiling for
  heap-indexed textures off the submit thread onto `victory-heap`, and defers slot publication until
  the copy is recorded. Expect up to the whole "textures ms MB" share off the submit thread
  (5–10 ms here); upstream measured their 96–116 ms texture pass falling to 33 ms on a much larger
  load (their `run-309`), with frames not waiting on it. Watch for the deferred-publication flicker
  risk in scenes that stream many textures at camera cuts.
- `VICTORY_UNMAPPED_SPLIT=0` (opt-out A/B): gives back the ~10 ms/frame texture-refresh saving
  `d46669dd` landed (16 % of kernel copies were failing reads against unmapped pages). The `=0` arm
  is the control, not a proposed default.

## Boot recipe each switch needs

No translation re-keying: none of the three touches `victory-shader/src`, so a new exe's keys match
the deployed cache (no cold-translate boot needed). Pair each arm against the control on the same
scene/cache, `VICTORY_DRAWCOST=1`, warm first, one exe name; `lights2/run-lights2.sh` /
`drive-lights2.py` / `compare-lights2.py` are ready and cover matched-beat picture diff and switch
lines. Slot rules: `mkdir slot.lock`, wait for the current owner, `rm -rf` after the game exits.

1. **DIRTY_ROWS**: arm `VICTORY_DIRTY_ROWS=1`, control with it unset (and `VICTORY_UNMAPPED_SPLIT`
   unset in both). Watch `textures ms MB` (detile/upload bytes) and `part-mb`-style copy counters.
2. **HEAP_WORKER**: arm `VICTORY_HEAP_WORKER=1`, control unset. New frame line
   (`victory_gpu::host`: "textures picked by index, their own thread (VICTORY_HEAP_WORKER), per
   frame: …"). Also worth one arm with `VICTORY_HEAP_WORKER=1 VICTORY_DIRTY_ROWS=1` to check the
   combination upstream could not measure apart.
3. **UNMAPPED_SPLIT**: arm `VICTORY_UNMAPPED_SPLIT=0`, control unset (=main behavior). This is the
   only switch whose A/B can regress, since its machinery is already on in the deployed exe.

## Gates run

- `cargo build -j8 --release --locked -p victory --features diagnostics --target x86_64-pc-windows-gnullvm`: **green**.
- `tools/macos/test-wine.sh -j8 --release --locked -p victory-gpu --lib --features diagnostics`:
  **566 passed, 1 failed** — the failure is `list::tests::unordered_access_clears_have_the_same_slots_in_both_layouts`,
  reproduced on base `30a8ad2a` in a throwaway worktree: pre-existing on main, not from these commits.
- `tools/macos/test-wine.sh … -p victory-hle --lib --features diagnostics`: **178 passed, 1 failed** —
  `modules::xpackage::tests::completed_installation_unregisters_progress_immediately`, also
  reproduced on base `30a8ad2a` (prefix state after the lights2 A/B boots; not from these commits).
- Native (macOS) `victory-gpu --lib --features diagnostics` 162 passed / 0 failed;
  native `victory-hle --lib --features diagnostics` 83 passed / 0 failed.

## Notes for the merge

- The full `victory-gpu` Wine suite (577 tests incl. ignored) was not run — only the lib suite; the
  two known-list failures above are the only red. Full Wine `victory-gpu` (527+), the drycheck and
  deploy are the finisher's job, as in `lights2/finish-lights2.sh`.
- The worktree `VIctory-macOS-cwbase` used for the base-failure reproduction was removed; `target/`
  in `VIctory-macOS-copywall` is ~fresh (release + test artifacts).
