# Binds split and lock fixes (`VICTORY_VIEWED_STRIPES`, `VICTORY_VIEW_LOCAL`, `VICTORY_KEEP_AFTER`)

2026-11-28 / 2026-11-29 · lane `binds` (`opus-binds` → orchestrator takeover) · A/B revision `558898c7` · pinned A/B executable `mactrack2/lights2/binds/victory.exe` (`sha256=d047b82e35c3d6e2…`) · deployed `main` `f82360fb`

## Bottom line

1. **Where the 80 µs/bind actually went (`sp-1`, AC power, 4,505 draws):**
   - Dispatch bind (`d-us`) = **83.1 µs** (`78.8 µs` in `d-tables` → `66.7 µs` in `d-mirror`): **`33.1 µs` in `d-book`** (dominated by `Viewed`'s single heap-wide mutex), **`12.2 µs` in `d-lock`** (`HostHeap` slot lock), **`8.0 µs` in `d-view-at`** (`VIEWS` read lock), `5.7 µs` in `d-fast`, `4.6 µs` in `d-make`, `7.0 µs` in `d-readable`.
   - Draw bind (`g-us`) = **108.4 µs** (`90.8 µs` in `g-mirror`): **`50.3 µs` in `g-book`** (`Viewed` mutex), **`11.4 µs` in `g-lock`**, **`12.7 µs` in `g-view-at`**, `7.5 µs` in `g-fast`, `6.3 µs` in `g-make`, `5.8 µs` in `g-readable`.
   - It was **not** D3DMetal view creation (`4.6–6.3 µs`) or encoder state (`pso` + `root-sig` + `constants` ≈ `1–3 µs`): **over half of every bind was lock contention on `bindless::Viewed` and `VIEWS`**.
2. **Splitting `Viewed` (`VICTORY_VIEWED_STRIPES=1`) + lock-free `view_local` (`VICTORY_VIEW_LOCAL=1`) crushed both binds and `sync heaps` (`ab-2`, 900 s, 4-stage A/B on battery/`lowpowermode 1`):**
   - **Stage 2 (`KEEP_AFTER` + `VIEWED_STRIPES`)** uses 64 `Viewed` stripes, atomic `texture_stripes`/`uav_stripes` masks, and single-pass `refresh()`:
     - At `>= 4,000` draws vs Stage 0 (12 pairs): **frame `−79.6 ms` (`−19.4%`, `12/12` lower)**; **`sync heaps` `−44.2 ms` (`−62.3%`, `12/12`)**; **`d-us` `124.0 → 70.2 µs` (`−42.0 µs`, `12/12`)**; **`g-us` `173.8 → 102.0 µs` (`−69.5 µs`, `12/12`)**; `d-viewed-lock` `35.0 → 0.56 µs` (`−98%`); `g-viewed-lock` `59.2 → 0.92 µs` (`−98%`); `d-lock` `18.0 → 5.5 µs` (`−71%`).
     - At `>= 3,000` draws vs Stage 0 (18 pairs): **frame `−90.1 ms` (`−22.1%`, `18/18` lower)**; draw-adjusted `−114.1 ms` (`15/18`).
     - Stage 2 vs Stage 1 holds `KEEP_AFTER` constant and isolates striping: **`−93.6 ms` (`8/8` lower) at 4,000+ draws, `−87.2 ms` (`18/18` lower) at 3,000+**.
   - **Stage 3 adds `VICTORY_VIEW_LOCAL=1`**, a 65,536-entry lock-free seqlock cache for ownerless `Constant`/`Sampler`/`ConsoleSampler`/`Placed` views:
     - Isolated Stage 2 → Stage 3 (`>= 4k`, 10 pairs): **frame `−19.4 ms` median (`−40.8 ms` mean, `8/10` lower)**; `g-view-at` `28.5 → 10.8 µs` (`10/10` lower); `g-us` `102.0 → 80.5 µs` (`−19.9 µs`, `10/10`); `d-us` `70.2 → 63.9 µs` (`−3.1 µs`, `9/10`).
     - Combined Stage 3 vs Stage 0 (`>= 4k`, 11 pairs): **frame `−126.6 ms` (`−30.3%`, `10/11` lower; draw-adjusted `−118.8 ms`, `10/11`)**; `d-us` `−46.3 µs` (`11/11`); `g-us` `−91.6 µs` (`11/11`); `sync heaps` `72.1 → 28.2 ms` (`−63%`, `11/11`); `mirror-ms` `1029 → 426 ms` (`−61.8%`, `11/11`).
     - Combined Stage 3 vs Stage 0 (`>= 3k`, 19 pairs): **frame `−115.5 ms` (`−28.6%`, `18/19` lower; draw-adjusted `−139.7 ms`, `18/19`)**.
   - **`VICTORY_KEEP_AFTER=1`** (Stage 1: drop replaced slot resource outside locks): `−8.6 ms` (`6/10`) at `4k+` (`−3.8 ms` draw-adjusted), `−12.6 ms` (`13/19`) at `3k+`. Small lock-hold tidy; modest impact once `Viewed` is striped.

## 1. The `sp-1` 80 µs split (`b1` build, `6fc3f0a3` + bindcost instrumentation)

Boot `sp-1` (900 s, `play7` to frame 6817, AC power, `mactrack2/lights2/binds/sp-1.analysis-{3000,4000}.txt`):
- Clean `rc=0`, 0 dumps, reaper ok.
- `>= 4,000` draws (`n=22` Stage 0 periods, median `4,505` draws, `264.0 ms/frame`):
  - **Dispatch (`3,128` binds/fr, `265.9 ms` summed, `83.13 µs/bind`):** `d-tables 78.76` → `d-mirror 66.69` → `d-book 33.09` (`d-view-at 8.04`, `d-lock 12.16`, `d-readable 7.02`, `d-fast 5.66`, `d-make 4.58`, `d-prepare 1.50`, `d-remake 1.34`, `d-defer 1.62`, `d-census 0.84`, `d-bindless 1.01`, `d-pso 0.41`, `d-root-sig 0.30`).
  - **Draw (`4,505` binds/fr, `496.7 ms` summed, `108.36 µs/bind`):** `g-tables 100.90` → `g-mirror 90.84` → `g-book 50.34` (`g-view-at 12.68`, `g-lock 11.41`, `g-fast 7.49`, `g-make 6.34`, `g-readable 5.81`, `g-prepare 3.00`, `g-constants 2.28`, `g-root-slots 1.52`).
- At `>= 3,000` draws (`n=41` Stage 0, median `4,175` draws, `239.8 ms/frame`): `d-us 78.31`, `d-book 28.23`, `d-lock 12.10`, `d-view-at 8.22`; `g-us 101.82`, `g-book 46.14`, `g-lock 11.11`, `g-view-at 13.26`.

## 2. What was built (2 commits on `binds` from `6fc3f0a3`)

1. **`385e04b4` `drawcost(bind): split bind cost across mirror, viewed lock, view_at and encode`** (`drawcost/bind.rs`, `drawcost.rs`, `draw.rs`): adds per-thread bind instrumentation (`bindcost` log line), zero-overhead relaxed load when `VICTORY_DRAWCOST=0`.
2. **`558898c7` `gpu(bindless,descriptor): VICTORY_KEEP_AFTER, VICTORY_VIEWED_STRIPES and VICTORY_VIEW_LOCAL`** (`bindless.rs`, `descriptor.rs`, `descriptor/host.rs`, `descriptor/view_local.rs`):
   - `VICTORY_KEEP_AFTER` (off by default): returns replaced `Held` resource + `GivenUp` wrapper from `keep_giving_up` so `host::retire` and `shadow::retain_exact` run after `HostHeap`'s slot and `kept` locks drop.
   - `VICTORY_VIEWED_STRIPES` (off by default): replaces `Viewed`'s single `Mutex<Inner>` with up to `VIEWED_STRIPES = 64` stripes of `VIEWED_RUN = 1024` slots each, plus `AtomicU64` `texture_stripes` and `uav_stripes` presence masks (`each_masked`) and a single-pass dirty-only hull merge in `bindless::refresh()`. When `VICTORY_VIEWED_STRIPES` is `Off` in non-test builds, `Viewed::with_slots` allocates `1` stripe (zero overhead).
   - `VICTORY_VIEW_LOCAL` (off by default): `65,536`-slot direct-mapped lock-free seqlock cache of ownerless `View` entries (`Constant`, `Sampler`, `ConsoleSampler`, `Placed`) keyed by `(index, generation)`, skipping `VIEWS.read()` on hits.

## 3. Tests (`b3` build, `558898c7`)

- Native `victory-gpu` `drawcost`: **11 passed, 0 failed**.
- Wine `victory-gpu` (`--features diagnostics`, switches off): **606 passed, 1 failed** (only the pre-existing `list::tests::unordered_access_clears_have_the_same_slots_in_both_layouts`), 23 ignored.
- Wine `victory-gpu` (`VICTORY_DRAWCOST=1 VICTORY_KEEP_AFTER=1 VICTORY_VIEWED_STRIPES=1 VICTORY_VIEW_LOCAL=1`): **606 passed, 1 failed** (same pre-existing `list::` test), 23 ignored.
- Non-diagnostics `cargo check -p victory`: **PASS** (5 warnings). Release build pinned `lights2/binds/victory.exe`.

## 4. The `ab-2` 4-stage A/B boot (`b3` exe, 900 s, `play7`)

Note on `ab-1`: `ab-1` (17:35–18:05 EST) was interrupted by macOS Clamshell Sleep (`pmset`: 84 s + 906 s + 583 s sleeps) AND uncovered an `each()` 64-stripe scan overhead in `bindless.rs` (`d-viewed-lock 73 µs` in Stage 0). Both were fixed (`b3`: single-pass `refresh`, `texture_stripes`/`uav_stripes` masks, 1-stripe `Off` path, `caffeinate -dimsu` for `ab-2`).

`ab-2` ran awake under `caffeinate -dimsu` (`pmset -g` showed `lowpowermode 1` on battery, scaling all absolute wall times ~1.45× across all 4 stages uniformly):
- **Health:** `rc=0`, frame `5846` (`world+2241`), 0 dumps, 0 panics, 0 device losses, peak GPU `10.93 GiB`, peak wired `12.85 GiB`, reaper clean (`2.6 GiB` wired after).
- **Stage 0 control sanity (`>= 4k`):** `d-viewed-lock = 35.00 µs`, `g-viewed-lock = 59.17 µs` (no regression).
- **Flicker & picture:** `kept-old-view` sums `{0: 4825, 1: 6359, 2: 4911, 3: 3350}`, null-read lines `{0: 594, 1: 555, 2: 493, 3: 411}` — no flicker regression in Stages 2–3. Inspected `shots/ab-2/frame-4096.png` and route captures across Stages 0–3 (`t00798`..`t00898`) vs `shots/sp-1/` (`t00525`..`t00603`): matches `main` (same pre-existing hair-strand streaks and distant NPC face-box artifact present in Stage 0 and `sp-1`, zero new defects).

**Per-stage medians at `>= 4,000` draws (`ab-2.analysis-4000.txt`, 52 deep periods):**

| Stage | n | draws | frame ms | d-us | d-viewed-lock | g-us | g-viewed-lock | g-view-at | mirror-ms | sync heaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0 control** | 16 | 4,542 | 414.0 | 124.0 | 35.00 | 173.8 | 59.17 | 17.70 | 1029.3 | 72.1 |
| **1 `+ KEEP_AFTER`** | 10 | 4,583 | 397.3 | 112.8 | 30.66 | 170.3 | 55.17 | 18.39 | 1026.2 | 72.7 |
| **2 `+ VIEWED_STRIPES`** | 12 | 4,618 | **302.4** | **70.2** | **0.56** | **102.0** | **0.92** | 28.49 | **523.9** | **28.0** |
| **3 `+ VIEW_LOCAL`** | 14 | 4,630 | **285.2** | **63.9** | **0.54** | **80.5** | **0.88** | **10.75** | **425.5** | **28.2** |

## 5. Next

1. Use the measured Stage 3 combination for the play recipe: `VICTORY_KEEP_AFTER=1 VICTORY_VIEWED_STRIPES=1 VICTORY_VIEW_LOCAL=1`. The paired gains above were measured on battery. AC performance needs its own measurement.
2. **Remaining bind & frame bottlenecks after `VIEWED_STRIPES` + `VIEW_LOCAL` (`ab-2` Stage 3):**
   - `wait` (GPU / fence wait) is now `101.5 ms` (biggest single submit item), `prepare` is `141.8 ms` (`sync heaps 28.2`, `deferred` ~`80 ms`), `g-us` is down to `80.5 µs` (`g-mirror 53.9` = `g-book 15.0` + `g-make 9.9` + `g-readable 9.5` + `g-fast 8.8` + `g-lock 3.9`).
   - Next major CPU/overlap lever remains **Submit Step 2** (prepare held segments waiting on title memory while previous submission runs) + **HLE `GetDiskFreeSpace*` / Wine thread stack lock holders** (`vmlock` row 3).

## 6. Integration and deployment

- Review found the cache's writers needed acquire ordering on the successful sequence CAS. `3b7c202b` adds it so adjacent writers order their stores to the slot's key and payload. The branch was then fast-forwarded into `main`.
- The reviewed candidate built with diagnostics and passed the non-diagnostics check. Wine GPU retests returned 606 passed and 23 ignored in each switch mode, with the known `list::tests::unordered_access_clears_have_the_same_slots_in_both_layouts` failure in both.
- The candidate boot on battery and a copied save reached world +281 frames and stopped at the requested target after 303 seconds. It exited with code 0, no crash dump, and a clean GPU reaper check. The captured prison scene at world +228 rendered at 4,630 draws. [Smoke log](binds/integration-smoke.log)
- `f82360fb` enables all three measured switches in the play recipe. The installed executable has SHA-256 `b03cdc02e213e9658575bc4509e63cf5415227786e21ea1b58e028e91dc86d8a`. The staged and installed launcher checks each passed 66/66. The previous executable is saved at `lights2/binds/victory-pre-binds.exe`. [Installed launcher check](binds/integration-dry-deployed.log)
