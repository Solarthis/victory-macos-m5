# GPU wall audit — 2026-11-28

## Verdict

**No existing measurement identifies a pass or switch likely to halve this Mac's late-scene GPU time.** The best next *GPU-work hypothesis* is pixel/compute work affected by render scale, but this is a low-confidence diagnostic, not a demonstrated fix: the play recipe already uses 0.5, and the only published half-scale result is a small gain on a different GPU. Rank the investigation below; do not present any entry as an established 2× saving. A pass-level Metal trace or working GPU timestamps are needed to prove a GPU-time change. Also attack CPU serialization and memory pressure independently: the late scene is hundreds of milliseconds, so halving a 67 ms wait alone would not deliver 30 fps.

The ledger's 50.8/64.7/67.0 ms values are **host fence waits**, not isolated GPU execution times. GPU timestamps did not advance in that run. The waits can include queueing, scheduling and synchronization; 67 ms is not a proven GPU-only floor. Its 1,132/3,746/5,548-draw windows are different scenes, not controlled scaling. See [stall ledger](stall-ledger.md) §4 and [switchproof](../switchproof/analysis.md): at similar ~4.6k draws the full/bare arms have 65.8/240.3 ms host wait, but many switches changed together.

| Rank | Candidate / next action | Evidence and limitation | Picture / status |
|---|---|---|---|
| 1 | **Render-scale sensitivity, 0.5 vs 1.0** | Valid, one-variable test of pixel-sensitive work on this Mac; 0.5 is already active. VI-BR-PORT found 12.6→13.3 fps at half scale on its test card, not a 2× result. A larger Mac effect is possible but unproven. | 0.5 has lower internal detail; 1.0 is the diagnostic expensive arm. No per-pass timing from this A/B alone. |
| 2 | **Trace compute and indirect draws / culling** | 5k6 late windows contain ~2,100 direct and ~1,180 indirect dispatches/frame; counts and draw counts vary independently. No timing or culling classification is logged. Upstream Mac #664 trace reports 31 ms compute, 8 fragment, 3 vertex in a *different* cell and machine, not this scene. | Identify expensive programs before changing them; suppressing culling could increase draws or break visibility. No safe tested local culling switch identified. |
| 3 | **RT shadow dispatch skip** (`a04f6012`) | Specific ray-shadow pass skip exists in VI-BR-PORT but is absent from local HEAD. Its prison walk was 21.9 vs 22.6 fps: no gain within noise. Ray miss and ray-only skinning/builder skip already enabled here. | May alter shadow/hair appearance; do not port as a speed fix without a matched local trace. |
| 4 | **Widened/barrier copies and batching** | Needed to keep overlapping views coherent. Different full/bare switchproof waits are confounded; no pass-level attribution or GPU copy time. | Risk stale textures/geometry if required copies omitted. |
| 5 | **Memory pressure / CPU submission** | Local late heap 10,227 MB and 278 ms submission gap in ledger; upstream #554 proposes dedup by physical backing, not a completed measured patch. This may improve total frame time, not necessarily GPU execution. | Preserve write tracking and alias correctness. |

### Exact next boot (diagnostic only; not run here)

The orchestrator's `rs35` is **not a scale treatment**: `lights2/rs35/settings.txt` contains `RENDER_SCALE=0.35`, but `logs/rs35.env` has `VICTORY_RENDER_SCALE=0.5`. `run.sh` exports arguments verbatim. Moreover, `resolution.rs::parse_render_scale` accepts only 0.5–1.0; 0.35 is rejected even with the prefix. Below 2/3 the title's maximum render size remains 2/3. Do not use rs35 as evidence of lower-scale performance.

After the game slot is released, use the same binary, seed, route and duration as the control, with only this correctly prefixed override. Claim the slot atomically per [SLOT-RULES](../SLOT-RULES.md); omit `--have-lock` only if the driver is allowed to manage it. From `mactrack2`:

```sh
if mkdir slot.lock 2>/dev/null; then
  printf '%s\n' 'opus-lights2 gpu-scale-audit: 1.0 treatment' > slot.lock/owner
  python3 lights2/drive-lights2.py scale1 --exe ~/Leonida/victory.exe --seconds 2100 --seed lights2/seed-ab --have-lock VICTORY_RENDER_SCALE=1.0 VICTORY_SELFCHECK=0
else
  printf '%s\n' 'Game slot occupied; do not boot.'
fi
```

Only run the second line if the `mkdir` succeeded. Confirm `logs/scale1.env` says 1.0 and the loader accepted it, then compare the same robbery camera/beat and draw windows to a matching 0.5 control with the same exe, cache warmth and duration; collect screenshot and wait distributions, not only fps. This asks whether increasing pixels changes observed wait/frame time; it cannot establish a 50% GPU reduction without a GPU trace. Release the lock only after the process exits, following slot rules. A new 0.35 experiment requires a deliberately changed and validated loader/title scale range; never assume the existing binary honors it.

## Dispatches and scene evidence

Counts below are per-frame averages from `logs/5k6-1.log` drawcost windows (10 frames each); `disp` and `ei-disp` are separate logged categories, not pass identities. These are samples, not a regression or causal experiment:

| End frame | draws/frame | direct dispatch | execute-indirect dispatch | host wait ms/frame |
|---:|---:|---:|---:|---:|
| 2901 | 992 | 1863 | 541 | 52.4 |
| 5341 | 2011 | 909 | 890 | 53.3 |
| 4651 | 2989 | 1758 | 902 | 68.3 |
| 6641 | 3700 | 2112 | 1188 | 93.2 |
| 3371 | 5514 | 1826 | 956 | 80.0 |
| 6931 | 3702 | 2107 | 1177 | see source line |

Indirect dispatch generally increases from light to heavy but is not proportional to draws; direct dispatch is non-monotonic. Counts do not establish workgroup sizes, execution cost, or which CS is culling. The `copystat` lines near frames 6931–6941 report **92 skinning and roughly 2,738–2,815 structure-builder dispatches left out per frame**; they are skipped, not executed. These are 5-second reporting windows, not the same 10-frame buckets. In `acc-final-2`, late tail windows report 98.6–133.3 skinning and 390.6–468.4 builder skips/frame; scenes and reporting windows differ. `VICTORY_RT_MISS=1` and startup `skinning=true builder=true` are in `logs/acc-final-2.env`/`.log`. No separate per-frame named culling count or CS shader timing was found; `disp` cannot be relabelled as culling.

The actual robbery capture [5k6 t02066](../shots/5k6-1/t02066.png) shows the interior, characters, lighting and HUD, title bar 2 fps / 542.6 ms / 3,174 draws. It is a screen image, not a GPU trace or pass breakdown. The periodic `frame-4096.png` is earlier outdoor imagery (e.g. `shots/ret-late-1/frame-4096.png`), not proof of a late-scene pass. [5k6 captures](../shots/5k6-1/) contain the late sequence; `shots` also has plane dumps. No late-scene `.gputrace`/RenderDoc pass capture was identified in the inspected artifacts. Screenshots cannot establish overdraw or GPU occupancy. Later capture permissions failed on some runs; do not infer that every run has a usable picture.

## Upstream audit (checked 2026-11-28 UTC)

These are distinct repositories. GitHub API `open_issues_count` includes pull requests; counts are not numbers of issues alone. Absence of a feature is based on local source/ancestor checks where stated, not a full semantic equivalence proof.

| Repository and verified HEAD | Findings / measured result | Here at `e83101341a1b804a8fa7ca241a43f58b29ee1997` |
|---|---|---|
| [mdsws/VIctory-macOS](https://github.com/mdsws/VIctory-macOS) | GitHub API returned **404** for repository, HEAD and issues. No current head, issue list or measurements verifiable; it may be unavailable, renamed or private. | Unknown; cannot claim up-to-date or already ported. |
| [edsuuu/VI-BR-PORT](https://github.com/edsuuu/VI-BR-PORT), `cf3394b681da15949d631b7f9fbc1407fff5bea2` | [Benchmarks](https://github.com/edsuuu/VI-BR-PORT/blob/cf3394b681da15949d631b7f9fbc1407fff5bea2/docs/BENCHMARKS.md): skinning skip `ab4571df0872ec525a4c133d357953fd19ed1e9f` + `1556de820308208a719be8fdef9f31931948ea02`, 6.8→10.9 fps opening; `46f467a0` card steps 12.4→16.3; `6349f8c0`/`2aa1895d` in-place 18.2→21.6/24.4. Shadow skip 21.9 vs 22.6. API returned no open non-PR issues in first 100. Windows numbers, not Mac results. | Equivalent ray-miss/skin+builder skip is ancestor `79cca45cf3e51cef7724fd13c7ea9dafb8701b1b` and on in recipe. Shadow skip `a04f6012e63b68023a4069149a33675fe16a434a` is not an ancestor and no local switch found. Card steps/in-place equivalence not established. |
| [halfwave50](https://github.com/halfwave50/VIctory-macOS-halfwave50), `main-mac` `744c221cb2df64a686d4276998afe63945148e86` | Requested historical range `bbeab5a94f5ef97d3b37e009cf50321bbd216f27`..`eec195de8e889f03706af98871f16db0ea195d72`: `SYNC_EPOCH` 3.06 vs 3.36 fps; `PLACED_AT_ONCE=keep` null reads 2162→0; `DESCRIPTOR_AS_DATA` 240 vs 244 frames/min with improved wake/spray. `DIRTY_ROWS` 3.19 vs 3.44 fps on repeats; `HEAP_WORKER` texture phase 96–116→33 ms in their run-309. See [lights2 report](../../opus-lights2.md) and [copywall](copywall.md). Open issues #9, #7, #3, #1; #7 reports 3.3–4.5→1.1–1.6 s/frame after lock reconvergence. New current head is beyond the locally inspected `eec195d`; no exhaustive diff through `744c221` done. | Nine earlier ports merged `3d8eceb5`; keep + descriptor-as-data tested locally and in play stack. Dirty rows/heap worker merged `621f6577`, default off; unmapped split already on. Historical range also contains `POINTER_PAGES`, `HALVES_WHOLE_WAVE`, `COALESCE_PIECES` and alias experiments: not established as ported; alias experiment was reverted upstream for loading regression. Do not assume all deltas landed. |
| [pragyaangaur](https://github.com/pragyaangaur/VIctory-macOS), `5b57b119c5a134e05a8990b7ea7d9247d85f49d9` | Open [#664](https://github.com/pragyaangaur/VIctory-macOS/issues/664): M5 Pro 24 GB static prison cell, cumulative stack 195→163 ms; Metal trace GPU busy 25%, compute ~31, fragment ~8, vertex ~3 ms/frame. Different machine, scene and stack. [#554](https://github.com/pragyaangaur/VIctory-macOS/issues/554) proposes physical-page dedup, estimates ~3 aliases/page; zero-copy pool increased wired memory on M3 Pro. [#585](https://github.com/pragyaangaur/VIctory-macOS/issues/585) reports target dumps freeze. | Local fork diverged; local RT combined skip and view padding/bounded index are present. No claim that the cumulative #664 stack or #554 proposal is implemented. |
| [DoubleGhosty/cool_fox](https://github.com/DoubleGhosty/cool_fox), `42b95b990f2dd05c34cf174f35b81df07a714cd7` | Open [#115](https://github.com/DoubleGhosty/cool_fox/issues/115): RTX 5070 Ti/Proton, card mirror 8192 + on-demand levels together reduced RSS 30→15.1 GB and raised ~4.6k-draw fps 4–6→11–12; individual effects unknown. This discrete-card result cannot be transferred directly to unified Mac memory. Open #114 covers repeated Wine query on holes; #90 reports gameplay crash. | No evidence that #115's paired intervention is present or appropriate here. Local memory-index fix exists, but is not the same change. |

## RT-shadow history and interpretation

[field-intel](../../field-intel.md) records the VI-BR-PORT no-gain result; [WAR-LEDGER](../../WAR-LEDGER.md) records the lights ports, but has no independent local `SKIP_RT_SHADOW` A/B. The upstream [commit](https://github.com/edsuuu/VI-BR-PORT/commit/a04f6012e63b68023a4069149a33675fe16a434a) names `CS_GenerateShadowMasks_Raytraced*`, `CS_RTShadowTrace*`, and `CS_RaytraceShadows*`. The upstream test saw no frame-time benefit; it does **not** report pass timings or prove why. Likely explanations include already-missed rays, little work in that scene, or another bottleneck; none is established. Local `RT_MISS` already skips ray-only builder/skinning but does not establish that these shadow dispatches are skipped. Repeating the same switch on this Mac needs a port and a controlled trace; no exact existing local boot command can enable it.
