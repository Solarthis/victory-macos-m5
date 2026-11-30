# VICTORY_UNIFIED three-arm boots (2026-11-29, deployed exe afcdfa0e / main 2a7f789d)
Worker died (API error) after the runs; orchestrator analysed the DC periods (AB=120, 120-frame periods, story A, play7, warm seed).
| arm | all-period median ms | heavy (>=4000 dr) median ms | deferred ms | peak GPU / wired GiB | swap peak | exit |
|---|---|---|---|---|---|---|
| A recipe | 215 | 227 (n=4) | 48.8 | 10.75 / 12.58 | 2.3 GB | 0 |
| B +SOFT_VIEWS=0 | 264 | 278 (n=3) | 53.5 | 10.55 / 12.36 | 2.3 GB | 0 |
| C +UNIFIED=1 | 500 | 630 (n=4) | 202 | 15.46 / 17.02 | 4.9 GB | -9 at the driver's normal stop, no dump |
Verdict: KILL. C is 2.3x slower than A, deferred prepare quadruples, wired memory reaches 17 GiB (0.13 GiB free, swap doubling) - within 1.2 GiB of the hang line. B (soft views off) is also slower than A (single boots, noise 30-60 ms). No draw-matched pairs at 120-frame periods; the gap is far outside noise. Picture not reviewed.
