# GPU compute study: what the ~48 ms compute channel is, and what can come off it (2026-11-29)

Desk study. Read-only: no build, test, boot or Wine. Source `src/VIctory-macOS` at `f82360fb`; refs without a directory are `crates/victory-gpu/src/`. New numbers come from re-parsing the existing `metal-comptime/` exports (the script, `enc.py`, ran from a session scratchpad that may be cleared. It reuses `metal-comptime/rank.py`'s XML reader: per-encoder union of Active GPU intervals, binned, plus compute-channel gaps). CPU chain: see [critical-path.md](critical-path.md), not redone here.

## Bottom line

1. **The runtime emits only a small slice of the compute time.** VIctory issues ~1,900–2,100 dispatches a frame on its own (indirect-argument clamps, widened-view copies, a few per-frame passes), about 37 % of the dispatch count. By the gather A/B's measured ~2.7 µs per one-group clamp, they cost **≤ ~5 ms** of the 48. **The title's own ~3,300 dispatches account for ≥ ~43 ms.**
2. **There is no mesh or geometry shader emulation on the compute channel.** The title's ~3,750 mesh dispatches a frame go through native `DispatchMesh` (`draw.rs:1756`) into Metal mesh render pipelines. No GS-as-compute pass exists on this path. Rectangle lists use a real GS (`victory-shader emit/mod.rs:86`). The RESUME-NOTES MS-as-compute and GS census belongs to the separate Vulkan/MoltenVK translator track, not to this one.
3. **The cost is shader execution inside about 11 long encoders a frame, not encoder or pass overhead.** Compute encoders that run ≥ 1 ms hold 78 % of compute time. The ~80 tiny encoders a frame plus all inter-encoder gaps cost **~2 ms**.
4. **The largest reductions are pixel count, dead ray-tracing work, and the clamps.** Expected savings are 8–20, 0–10 and 3–5 GPU ms. Even all three together leave the GPU at **~40–50 ms**. **33.3 ms total is not reachable on this workload** without title-content cuts or a much more efficient shader translation (§5).

## 1. Who emits compute (per frame, heavy scenes ~4.5k draws)

| Source | Where | Dispatches/frame | GPU ms (evidence) |
|---|---|---:|---|
| Title direct `Dispatch` | `draw.rs:1349` → `dispatch_on:1383` → `:1409` | ~2,300–2,400 (dsp-1 census); 3,334 title spans/frame incl. indirect in comptime (`dispatch/comptime-hash-counts.txt`, 300,063 / 30 s) | ≥ ~40 (residual) |
| Title `ExecuteIndirect` dispatch (all 1 record, no count) | `draw.rs:2338` → `:2585` | ~900–940 | in the above |
| Title ray dispatches skipped (`VICTORY_RT_MISS`) | `draw.rs:1357,2362`, `pipeline.rs:141,155` | −430 skinning/builder (not run) | 0 |
| **Runtime: hoisted clamps** (prelude `Dispatch(1,1,1)` + UAV barrier each) | `indirect.rs:1067 record_batch` (`:1134,:1184`) | ~860–1,060 | **2.8** (gather A/B: compute channel 45.7→42.9) |
| **Runtime: inline clamps** of indirect dispatches (windows refuse `kind == DISPATCH`) | `draw.rs:2443`, `indirect.rs:950 bound_with` | ~800 | ~1–2.5 (same µs/dispatch) |
| **Runtime: clamp windows** (draw/mesh) | `indirect.rs:444 windowed` (`:500`) | ~91–98 | <0.5 |
| Runtime: widened RGB32 history copies | `widened.rs:470/505`, `:513/572` | ~138 (0.22 MB) | <0.5 |
| Runtime: marked-UAV pass, depth-twin conversion | `draw.rs:3072` (`:3099`), `twin.rs:501` | per occurrence, not counted | small |
| Runtime: per-frame passes (composite, ambient, ambient estimate) | `composite.rs:237`, `ambient.rs:664,912`, `ambient_estimate.rs:468` | a handful | small, unmeasured |
| Title mesh (direct + indirect) | `draw.rs:1746/1756`, ExecuteIndirect mesh | 351 + ~3,400 | render channels (vertex 6.3, fragment 15.3) |

**Ownership of the 48 ms.** The runtime owns ≤ ~5 ms. That is an upper bound: it assumes all ~1,900 runtime dispatches cost what a hoisted clamp does. The title owns the rest.

**Dispatch shape (dsp-1 census, `dispatch.md` §1).** Direct dispatches total 545k groups a frame:

- 669 have 1 group, 612 have 2–8, 620 have 9–64 and 237 have 65–512.
- **146 have more than 512 groups.** Those few big dispatches (full-screen or volume passes at 960×540 internal) must carry most of the groups. The top-10 programs by count add up to only ~16k groups a frame.

## 2. Shader work versus per-dispatch, encoder and pass overhead

Source: `metal-comptime/*.xml`, PID 6850, the 29.997 s dispatch-sample span. Per-frame values are scaled to the 47.9 ms compute baseline.

| Compute encoders, binned by GPU busy | Count (30 s) | Share of compute GPU time | ≈ ms/frame |
|---|---:|---:|---:|
| < 50 µs | 7,304 (~80/frame) | 1.9 % | 0.9 |
| 50 µs – 1 ms | 2,900 | 20 % | 9.6 |
| 1 – 5 ms | 761 | 43 % | 20.4 |
| ≥ 5 ms (top: 19.0, 16.7, 12.5 ms) | 222 (~2.5/frame) | 36 % | 17.1 |
| Gaps < 50 µs between compute intervals | 5,977 | 2.4 % of busy | ~1.1 |

The trace had ~373 compute, ~457 render and ~66 blit encoders a second. That is about 125 compute encoders a frame, not thousands. D3DMetal packs about 30 dispatches into each encoder. Every encoder shows as one continuous active interval, so Instruments cannot see inside it.

- **Per-encoder overhead is about 2 ms a frame at most:** tiny encoders plus gaps.
- **Per-dispatch fixed cost inside an encoder** has one real measurement, the gather A/B. Removing ~1,020 one-group clamp dispatches and their barriers saved 2.8 ms of compute (indicative, 2 periods), about **2.7 µs each**. At that rate the title's ~3,300 dispatches would cost **≤ ~9 ms** in serialization bubbles. That is an upper bound.
- **Whether D3DMetal serializes barrier-free dispatches is unknown.** The title issues only ~256 UAV barriers for ~3,300 dispatches, so it permits concurrency.
- **The rest, ≥ ~33 ms, is shader execution in ~11 long encoders a frame.** That cost is inflated by the translation:
  - GFX10 ISA → DXIL → Metal;
  - wave64 programs run as 32-lane halves or lockstep (`emit/mod.rs:618–660`, `wave32.rs`);
  - write marks: an extra table load and bitmap load on every heap-UAV store (`emit/lower.rs:5241`);
  - 64-bit image atomics emulated with locks, which `docs/macos.md:155` places in alpha prepasses, i.e. pixel work.
- **TBDR load/store from render-pass breaks.** There are 315 breaks a frame: 211 barrier, 96 clamp, 95 target, 34 dispatch (`logs/metal-comptime.log:326379`). They land on the render channels, not compute. Their cost is unmeasured. The 96 clamp breaks are the only runtime-owned ones.
- **The hash join cannot fix attribution.** D3DMetal encodes at submission, so host D3D12 call times do not fall inside encoder host lifetimes: only 15k of 300k spans landed in any encoder. That is why the three naming attempts failed.

## 3. Reductions ranked by expected GPU ms/frame

| # | Change | State | Expected GPU saving | Risk |
|---|---|---|---:|---|
| 1 | **Internal render 960×540 → 640×360**: `VICTORY_OUTPUT=1280x720` (`victory-loader/src/resolution.rs:62`). The scale floor is 0.5 (`:19–28`), and below 2/3 the max render size stays at 2/3. | Implemented, off-recipe. The old pair was confounded by CPU limits ("0 bankable"). | **8–20**, if ≥ 50 % of compute+fragment scales with pixels; the 146 big dispatches suggest it does | Visible softness; must check the title really shrinks its buffers |
| 2 | **Skip ray *consumers* that compute constant results under `RT_MISS`**: RT shadow trace, shadow-mask generation, reflection trace and their denoisers. Upstream names: `CS_GenerateShadowMasks_Raytraced*`, `CS_RTShadowTrace*`, `CS_RaytraceShadows*` (VI-BR-PORT `a04f6012`). Write the miss value with a UAV clear instead. | Not implemented. Only skinning and builder are skipped (`pipeline.rs:98–175`). | **0–10**, unknown until named | Wrong shadows if the constant or the output set is wrong |
| 3 | **Runtime clamps**: `VICTORY_CLAMP_GATHER=1` (merged, `indirect.rs:165`, not in `play-recipe.sh`), plus dispatch-kind clamp windows (drop the `kind == DISPATCH` exclusion at `draw.rs:2443`; records are 12 B like mesh) | Gather: merged, off. Windows: design only (`dispatch.md` §6.3) | **3–5** (2.8 measured + 1–2.5) | Low; records are word-identical in tests |

**No GPU effect:**

- `VICTORY_DISPATCH_MERGE`: it shares tables only and the GPU gets the same dispatches.
- Hoisting compute out of render passes: the title's dispatches already sit in compute encoders.
- Batching per-draw emulation: nothing on this path emulates per draw.

## 4. Implementation plans for one worker

### Reduction #1 needs no code: run the measurement

Boot one A/B on the same exe and seed, with `VICTORY_OUTPUT=1280x720` against the recipe. Record a Metal System Trace in each arm.

- **Confirm:** 4k+ draw windows show ≥ 8 ms less compute+fragment busy per frame.
- **Kill:** less than 4 ms.
- Check `logs/*.env` and the loader line to see that the title applied the setting.

### First code change: reduction #2, behind `VICTORY_RT_DEAD` (default off, `ab1`-capable)

1. **Name the programs (no picture change).** At compute pipeline creation (`pipeline.rs:832 create_compute`, `:855 _x`), extract the entry-point name from the container. The DXIL bitcode carries it, and `RayOnly::of` (`pipeline.rs:117`) already byte-scans for `CSComputeSkinning`. Log `hash → name` once. Join the result to `dispatch/comptime-hash-counts.txt` and to the census's big-dispatch programs. This alone answers "what is the compute work" for the 146 big dispatches.
2. **Classify the programs.** Add `RayOnly::DeadUnderMiss` for names matching the upstream patterns, plus any denoise program that reads only their outputs. Confirm each from the step-1 log.
3. **Skip and substitute.** At `draw.rs:1357` and `:2362`, when `VICTORY_RT_DEAD` is on, `RT_MISS` is on and the program is dead:
   - skip the dispatch;
   - record a `ClearUnorderedAccessView*` of its bound output UAVs to the value one diagnostic run captured with the switch off (via `texback`).
   - Count skips in the drawcost line.
4. **Tests** (in `pipeline.rs` tests, next to `the_skinning_for_rays_is_known_by_its_entry_points_name` at `:1356`):
   - name matching;
   - switch off means no change;
   - a skipped dispatch's UAV ends at the clear value.

   Run with Wine, victory-gpu, `--features diagnostics --test-threads=1`.
5. **Decision measurement:** a paired Metal trace, `ab1` schedule, 4k+ draws.
   - **Keep:** compute-channel busy drops ≥ 3 ms/frame and the screenshots of lit/shadowed cells match.
   - **Kill:** a drop under 3 ms, or any visible shadow change.

## 5. Lowest reachable GPU time, and whether 33.3 ms total is plausible

GPU busy today is 68.4 ms: compute 47.9, fragment 15.3, vertex 6.3.

| Case | GPU ms/frame |
|---|---:|
| #3 only | 64–66 |
| #1–#3, realistic | ~45–55 |
| #1–#3, optimistic (pixel-proportional work ≥ 65 %, RT dead ~10 ms) | ~38–42 |

**33.3 ms total is not plausible on this workload.** The GPU alone stays above 33 ms in every case above. The CPU chain's ideal-pipelining floor is ~94 ms (critical-path.md).

Getting there needs three things together:

- **Less title content:** quality and LOD settings, or disabling whole effects (volumetrics, SSR/AO, RT denoise) through title switches.
- **A cheaper shader translation for the ~11 heavy encoders a frame.** For example, native wave32 or SIMD-group forms instead of halves or lockstep, and dropping write marks where copy-back is not needed. That first needs step 1's names and a per-program GPU A/B.
- **A different submit architecture**, to take ~160 ms off the CPU chain.

Without all three, ~15–20 FPS is the GPU-side ceiling at 4.5k draws.
