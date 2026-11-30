# VIctory for macOS: an Apple Silicon M5 performance investigation

This is a fork of [VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS), which is built on [VIctory](https://github.com/Marvisak/VIctory). Those projects run the Xbox Series build of Grand Theft Auto VI on a PC or a Mac from a copy of the game that you own. This fork holds the runtime changes and measurements from one attempt to make the game playable on a single Mac.

**The attempt did not reach a playable frame rate, and active work here has stopped.** On a MacBook Pro M5 the game loads into the world, renders it correctly and stays up for long runs, at about 4 to 5 frames per second in heavy scenes. The target was 30. Everything we learned is written down here so that more experienced developers can pick it up.

**No game files are in this repository, and none will be accepted.** There are no executables, assets, shaders, saves, keys or screenshots from the game. You need your own copy of the game. This project is not affiliated with or endorsed by Rockstar Games or Take-Two Interactive.

The upstream project's own README is kept as [README-upstream.md](README-upstream.md). It covers how the runtime works and how to build and run it.

## The machine

| | |
| --- | --- |
| Model | MacBook Pro, Apple M5 (Mac17,2) |
| CPU and GPU | 10 CPU cores, 10 GPU cores |
| Memory | 24 GB unified |
| Display | 3024 x 1964 built-in |
| System | macOS 26.6 |
| Graphics path | CrossOver Wine, D3DMetal 4.0 beta 3, Metal |
| Game build | 1.0.2.1, Series S profile, 720p present, half render scale |

## Where it ended up

![Frame budget of one heavy frame](docs/m5-investigation/frame-budget.svg)

Frame times are medians over heavy frames (4,000 or more draws) with the shader compile queue quiet, on three saves:

| Save | Heavy-frame median | Frames within 33.3 ms |
| --- | --- | --- |
| Story start | 196 ms | under 1% |
| Intro | 281 ms | under 1% |
| Free roam | 259 ms | under 1% |

The last change that was kept (`VICTORY_PUMP_ON_RETIRE`) took the story save to about 185 to 190 ms. All runs exited cleanly and the picture was correct.

## Why it is slow

A heavy frame is about 4,500 draws and about 4,000 compute dispatches, sent to the GPU as roughly 9 submissions that run one after another. Each submission has three costs:

- **CPU preparation, about 94 ms a frame.** The console build writes GPU data straight into memory it shares with the GPU. On a desktop API the runtime has to notice those writes (page protection and write marks), copy the changed pages into host buffers, and keep descriptor heaps in step. About 86 MB of changed pages are refreshed every heavy frame.
- **GPU execution, about 68 ms a frame.** About 48 ms of that is the game's own compute shaders: machine-learning tensor operations, skinning, ray tracing passes, and hair and cloth simulation. The M5's GPU is simply slower at this workload than the console it was written for, and it goes through two translation layers first.
- **Copy-back, about 15 ms a frame.** Results the game reads back have to be copied out of host buffers.

The GPU work alone is twice the 33.3 ms budget. No amount of CPU tuning in the runtime closes that gap.

## What we tried

Every change was measured on real gameplay with an in-run A/B schedule, because run-to-run noise on this machine is 30 to 60 ms. The full record is in [docs/m5-investigation](docs/m5-investigation/README.md).

| Change | Result |
| --- | --- |
| Release held work on every retired submission (`VICTORY_PUMP_ON_RETIRE`) | Kept: 7 ms faster |
| Submit ahead of fences, upload pool, exact page lists and earlier recipe switches | Kept: these took frames from seconds to about 200 ms |
| Inline constant buffers, 16-byte aligned | Slower, dropped |
| Heap dirty scan | No change in frame time |
| Early submit of the next submission under the previous GPU work | No eligible submissions, dropped |
| Zero-copy unified memory (`VICTORY_UNIFIED`) | 2.8 times slower and close to the wired-memory limit |
| Skipping ray tracing or ML compute families | No gain, and a black picture for ray tracing |
| Lower output resolution | No gain |
| Disjoint refresh spans | Would save 0.2 ms, not built |
| Guard pages once per flush | Measured target of 5 to 10 ms, not finished |

## How we would go on

In order of expected payoff:

1. **Cut the compute work.** 48 ms of GPU time is title compute. The ML tensor passes and skinning are the largest families. Running them at a lower rate, at lower precision, or through a native Metal path instead of translated DXIL is the only lever of the right size.
2. **Overlap CPU and GPU.** Submissions run strictly in series. Preparing the next submission while the GPU runs the previous one needs per-submission write tracking in place of the single global write-mark bitmap. The ideal floor with full overlap is about 95 to 100 ms.
3. **Make the refresh cheaper.** Guarding pages once per flush instead of once per range is worth 5 to 10 ms. Sharing memory with the GPU without the wired-memory cost would remove the copies entirely.
4. **Bring in upstream's heap-sync work.** Upstream has moved on by more than 300 commits. Its best figure on an M5 Pro was in the same range as ours, but the two lines of work have not been combined.

## What we need help with

- Metal and GPU performance engineers who can profile the translated compute shaders and say what a native path would cost.
- Anyone who knows D3DMetal or Wine internals well enough to explain the per-submission overhead and the wired-memory behaviour.
- People with faster Apple Silicon (M5 Pro or Max, M4 Max, Ultra) who can repeat the measurements. The GPU share should fall on those machines and the CPU share will not.
- Review of the fault-tracking and heap-sync code for anything we missed.

Issues and pull requests are open. You are welcome to fork this, take any part of it, or carry the changes upstream. Nobody is actively maintaining this fork, so replies may be slow.

## Licence

GPL-3.0, the same as upstream. See [LICENSE](LICENSE).
