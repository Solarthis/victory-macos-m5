# Metal System Trace at 4,000+ draws

**Host submission is the limit in this capture.** At 4,647 draws/frame on average, the game took 342 ms/frame and used the GPU for 68.4 ms/frame (20.0% of wall time). The entire system used the GPU for 70.6 ms/frame (20.6%). Host submission preparation alone took 206.6 ms/frame on average. Compute was the largest GPU cost at 47.9 ms/frame.

## Capture

Main `34cb9673`, deployed warm `~/Leonida/victory.exe` (SHA-256 `05ef4b206e741f509f01f9386a8686847f3f48f5b6565884853d28fadb458472`), Series S play7 route. Reused the warmed nopr-1 translation cache as the seed and ran the normal play recipe. The driver reported compile completion six seconds after world entry. The trace's graphics compiler activity table had zero rows.

`xctrace record --template 'Metal System Trace' --attach 93051 --time-limit 30s --output trace.trace` recorded the Wine host process running victory.exe. Instruments recorded from 12:14:34.846 to 12:15:05.991 UTC on 2026-11-28. The comparison uses seven complete ten-frame drawcost windows inside the requested 30 seconds, from 12:14:38.607 to 12:15:02.556 UTC. It excludes partial edge windows. The window was on the prison-cell route around the first camera and movement inputs.

[Trace](metal-main-1/trace.trace) · [TOC](metal-main-1/toc.xml) · [Reproduction commands](metal-main-1/export.sh) · [Analysis script](metal-main-1/analyze.py) · [Numeric output](metal-main-1/analysis.txt) · [Game log](../logs/metal-main-1.log) · [Driver and reaper](metal-main-1/driver.out)

## GPU passes ranked by execution time

Joined active `metal-gpu-intervals` to `metal-application-encoders-list` by encoder ID for PID 93051. All GPU intervals inside the matched window were attributed. Each row is the union of active time for the label across its encoder instances, including both render stages where applicable. Labels are Metal's generic encoder ordinals, which can recur across command buffers. They identify encoder groups. The trace supplies no title-level shader or semantic pass names. GPU stage or group timings can overlap, so use the union across all active intervals for total GPU busy.

| Rank | Encoder label | Instances | Total GPU ms | GPU ms/frame | Median ms/instance | Longest ms/instance |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Compute Command 0 | 1,037 | 975.0 | 13.93 | 0.208 | 13.422 |
| 2 | Compute Command 5 | 377 | 659.4 | 9.42 | 0.128 | 12.620 |
| 3 | Compute Command 4 | 536 | 307.5 | 4.39 | 0.013 | 8.550 |
| 4 | Compute Command 3 | 336 | 305.6 | 4.37 | 0.142 | 8.185 |
| 5 | Compute Command 1 | 496 | 229.1 | 3.27 | 0.102 | 11.771 |
| 6 | Render Command 4 | 444 | 213.6 | 3.05 | 0.253 | 3.876 |
| 7 | Render Command 3 | 581 | 150.6 | 2.15 | 0.066 | 6.541 |
| 8 | Render Command 2 | 513 | 144.4 | 2.06 | 0.052 | 3.638 |
| 9 | Compute Command 9 | 264 | 116.5 | 1.66 | 0.156 | 2.572 |
| 10 | Render Command 0 | 356 | 113.1 | 1.62 | 0.047 | 1.543 |

Compute-channel activity was 47.9 ms/frame, including any blits executing on that channel. Fragment was 15.3 ms/frame and vertex was 6.3 ms/frame. Compute Command 0 and 5 together accounted for 23.3 ms/frame. Their longest individual instances were encoder IDs `62689019061` and `62621843624`, respectively.

## Overlap and fence sanity check

In 23.949 seconds of matched wall time, game GPU execution occupied 4.791 s. The union of host Metal `Encoding` intervals occupied 1.176 s, of which 0.235 s coincided with game GPU execution. That is 20.0% of the measured Metal encoding span and 4.9% of game GPU busy. This overlap covers the Metal application intervals only. It measures neither all CPU work nor all submission preparation. Drawcost separately reports 308.7 ms/frame in its submit phase, including 206.6 ms/frame preparing and 87.4 ms/frame waiting at the host fence. System GPU idle was 79.4% across the comparison.

| End frame | Draws/frame | Frame ms | Game GPU busy ms/frame | System GPU busy ms/frame | Host fence ms/frame |
|---:|---:|---:|---:|---:|---:|
| 3081 | 5,111 | 384.2 | 66.6 | 68.9 | 84.5 |
| 3091 | 4,488 | 281.4 | 60.7 | 62.3 | 77.4 |
| 3101 | 4,919 | 300.8 | 66.1 | 67.5 | 87.7 |
| 3111 | 4,408 | 349.3 | 73.8 | 75.8 | 96.5 |
| 3121 | 4,643 | 349.3 | 67.8 | 70.6 | 84.8 |
| 3131 | 4,298 | 340.4 | 67.6 | 69.4 | 84.2 |
| 3141 | 4,659 | 389.5 | 76.5 | 79.9 | 96.5 |
| **Mean** | **4,647** | **342.1** | **68.4** | **70.6** | **87.4** |

Over the same 70 frames, host fence time summed to 6.118 s, versus 4.791 s of game GPU busy, a gap of 1.327 s or 19.0 ms/frame. These are matched-window aggregates. The difference does not resolve the exact timing of individual fences. It confirms that the earlier 67 ms host fence observation cannot establish a GPU execution floor. This capture independently measures a similar numerical GPU duration in a different window.

The game exited, the slot was released, and the post-run reaper reported no stuck processes and 2.5 GiB wired. A follow-up `gpu-reaper.sh --check` returned 0.

## Compute shader identity capture

The `encnames` worktree starts from the same main revision, `34cb9673`.
The Windows build records D3D12 commands. D3DMetal creates the Metal
encoders internally. With `MTL_DEBUG_LABELS=1`, the first build wrapped
direct and indirect title dispatches in D3D12 debug events carrying the
compute shader's logged hash. D3DMetal 4.0 beta 3 reported
`Unsupported: ID3D12GraphicsCommandListMTL::BeginEvent` and the
corresponding `EndEvent` warning at runtime.

The 30-second capture attached to Wine PID 99000 at 12:26:30 UTC.
Seven complete ten-frame windows averaged 4,598 draws per frame and
91.01 ms/frame of game GPU busy. The compiler activity export contained
964 rows, so the timing differs from the compiler-quiet baseline.
Both top groups remained generic, and the object-label, event and
command-buffer exports contained no dispatched shader label.

| Compute rank | Encoder label | Instances | GPU ms/frame |
|---:|---|---:|---:|
| 1 | Compute Command 0 | 1,232 | 20.54 |
| 2 | Compute Command 5 | 296 | 11.50 |
| 3 | Compute Command 4 | 653 | 5.09 |
| 4 | Compute Command 3 | 246 | 4.35 |
| 5 | Compute Command 2 | 367 | 3.42 |

[Metal trace](metal-encnames-1/trace.trace) · [Encoder export](metal-encnames-1/metal-application-encoders-list.xml) · [Ranked timings](metal-encnames-1/analysis.txt) · [Game log](../logs/metal-encnames-1.log)

The fallback build also called `ID3D12GraphicsCommandList::SetName`
before each title compute dispatch to test whether D3DMetal forwards
the D3D12 list name to its Metal command buffers. The name identified
the last recorded compute dispatch on that list. The second 30-second
capture attached to Wine PID 2317 at 12:29:34 UTC. It contained 28,068
encoder rows and 3,497 command-buffer submission rows. The supplied
names appeared in neither table, the object-label table, nor the event
table. The title dropped below 4,000 draws per frame after triggering,
so this capture serves as a label propagation check. Neither build
identified the shaders behind Compute Command 0 or 5.

The per-run executables were staged alongside their captures and
launched under the shared slot. Both runs released the slot, and the
reaper reported no stuck processes after either run. The release build
with diagnostics and the check without diagnostics both passed.

[Fallback trace](metal-encnames-2/trace.trace) · [Encoder export](metal-encnames-2/metal-application-encoders-list.xml) · [Command-buffer export](metal-encnames-2/metal-application-command-buffer-submissions.xml) · [Object labels](metal-encnames-2/metal-object-label.xml)

## Compute dispatch timing capture

The `comptime` diagnostics build from main `34cb9673` adds
`VICTORY_COMPUTE_TIME=1`. It records wall-clock spans for direct and
indirect title compute dispatches, grouped by shader hash. The sampling
window starts at a drawcost reading above 4,000 draws/frame after the
capture trigger and emits host encode rankings every 10 seconds. The
D3DMetal bundle contains no public encoder headers, and Victory's
existing D3D12 timestamp implementation documents that D3DMetal
returns zero timestamp values at a frequency of 60. The ranking
script takes GPU durations from Instruments and uses the host spans
only to propose shader identities.

The Metal capture attached to Wine PID 6850 from 12:42:39.171 to
12:43:22.448 UTC. The dispatch sample span was 29.997 seconds and
contained 300,063 calls. The 60 complete drawcost frames inside it
averaged 4,629.5 draws/frame. The join selected 11,187 active compute
encoders with complete host lifetimes inside the sample span. For
each encoder it unions the GPU-active intervals and accepts a hash
only if the host overlap is unambiguous over a ±1 ms origin shift.
The durations below sum per-encoder GPU time.

| Encoder group | GPU ms across the sample | GPU ms with a candidate hash | Candidate hash |
|---|---:|---:|---|
| Compute Command 0 | 1,318.094 | 3.933 | `ce684a9201818f3f` |
| Compute Command 5 | 846.589 | 0 | Unresolved |
| All compute groups | 4,229.718 | 3.933 | |

The overlap accounts for 0.093% of measured GPU encoder time. At
nominal clock alignment, Command 0 had 652.7 ms with multiple
overlapping hashes and 480.9 ms with no dispatch overlap. The
corresponding values for Command 5 were 98.7 ms and 670.7 ms. A
±0.5–1 ms sensitivity check shifts the candidate weights enough to
change the ranking. Instruments exported 4,019 shader inventory
rows, but no shader profiler interval or sample rows to join to the
encoders. This run leaves the two dominant shader identities and
their programs unresolved. The 3.933 ms overlap identifies a
candidate for an individual Command 0 instance only.

The diagnostics release build passed. The game exited, the slot
was released, and the reaper reported 1.9 GiB wired with no stuck
processes.

[Attribution output](metal-comptime/analysis.txt) · [Ranking script](metal-comptime/rank.py) · [Metal trace](metal-comptime/trace.trace) · [Game log](../logs/metal-comptime.log) · [Build log](comptime-build.log)

## Metal encoder ordinal check

The existing comptime encoder export shows that the numeric suffix spans
encoder types and repeats across command buffers. In trace frame 2,
command buffer ID `66347355895` begins with Compute Command 0,
Render Command 1, Compute Command 2, Render Command 3,
Compute Command 4, Render Command 5, and Compute Command 6.
Its sixth compute encoder is Compute Command 10.

Resolving XML references and grouping by the exported Metal frame number,
Compute Command 0 occurs more than once in 102 of the 117 frames containing
it. Compute Command 5 occurs more than once in 102 of the 106 frames
containing it. Frame 74 contains 21 distinct Compute Command 0 encoders
in 21 distinct command buffers. A 60-frame mode of frame-wide compute
ordinals cannot identify the shader behind either label group. Attribution
requires a join from Metal command-buffer and encoder IDs to the pipeline
bound at the first dispatch in each encoder. The comptime worktree records
D3D12 dispatches and D3DMetal owns that Metal encoder creation path.

[Encoder export](metal-comptime/metal-application-encoders-list.xml)
