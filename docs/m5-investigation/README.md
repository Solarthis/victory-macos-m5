# M5 investigation notes

These are the working notes from the performance investigation described in the [top-level README](../../README.md). They were written during the work, mostly by AI coding agents under the owner's direction, and are published as they were, with personal details removed. They refer to local paths and scripts (`mactrack2/`, `lights2/`, `~/Leonida`) that are not part of this repository.

## How the measurements were taken

- Real gameplay on copied saves, driven by a script along a fixed route, never menus or synthetic frames.
- Only frames after the shader compile queue went quiet, and only periods with 4,000 or more draws, were compared.
- Switches were toggled inside one run on a staged schedule (`VICTORY_DRAWCOST=1`, `VICTORY_DRAWCOST_AB`), and results were taken as drift-cancelled triplets. Separate runs differ by 30 to 60 ms on this machine, which hides any change smaller than that.

## Studies

| File | What it covers |
| --- | --- |
| [critical-path.md](studies/critical-path.md) | The frame budget: where the time in a heavy frame goes, and the floors |
| [gpu-trace.md](studies/gpu-trace.md), [gpu-wall.md](studies/gpu-wall.md) | Metal captures: 68 ms of GPU execution a frame |
| [gpu-compute-study.md](studies/gpu-compute-study.md) | The 48 ms of compute, by encoder and shader family |
| [compute-skip-bound.md](studies/compute-skip-bound.md), [ml-skip-repeat.md](studies/ml-skip-repeat.md) | What skipping whole compute families would buy |
| [coverage-baseline.md](studies/coverage-baseline.md) | Baseline frame times on the three saves |
| [pump-on-retire.md](studies/pump-on-retire.md) | The last change kept: 7 ms |
| [early-submit-design.md](studies/early-submit-design.md), [early-submit-result.md](studies/early-submit-result.md) | Overlapping CPU preparation with GPU work, and why nothing was eligible |
| [zero-copy-study.md](studies/zero-copy-study.md), [unified-memory.md](studies/unified-memory.md) | Sharing memory with the GPU instead of copying |
| [refresh-split.md](studies/refresh-split.md), [disjoint-spans.md](studies/disjoint-spans.md) | Where the page refresh spends its time |
| [heap-sync-port-triage.md](studies/heap-sync-port-triage.md), [heapsync.md](studies/heapsync.md) | Descriptor heap sync, and the size of the upstream port |
| [copywall.md](studies/copywall.md), [perdraw.md](studies/perdraw.md), [binds.md](studies/binds.md), [retire.md](studies/retire.md), [dispatch.md](studies/dispatch.md), [culling.md](studies/culling.md), [gather.md](studies/gather.md) | Earlier studies of copies, per-draw cost, binds, retire, dispatch and culling |
| [stall-ledger.md](studies/stall-ledger.md), [breakthrough-vmlock.md](studies/breakthrough-vmlock.md) | Stalls and the kernel VM lock |

## Patches

[patches/](patches) holds experiments that were not merged: early submit, the refresh time-split counters, the disjoint-spans sizing counters, inline constant buffers and compute shader entry-name logging. They apply to the `main` branch of this fork or close to it.
