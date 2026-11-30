# Skip-family upper bounds (VICTORY_SKIP_PIPELINES), 2026-11-29 14:01-14:39Z

## Verdict
| family skipped | skipped dispatches/frame | frame-time result | resolvable? | picture |
|---|---|---|---|---|
| RT, all rt-programs.tsv (342) | ~768 (103 direct + 665 indirect) | **slower**: +77 to +162 ms vs display-on controls, +15/+29 vs locked controls | no speedup; no bound obtained | black/flat after the world starts |
| ML tensor ops (49 hashes) | ~915 direct, 0 indirect | -131 to -151 ms vs adjacent locked controls (24/25 pairs); only -8 ms vs cov-story2 | **not proven**: control-to-control spread is ~130 ms | looks normal in early captures; gameplay not seen (locked) |
| RaytracingResolve only (213) | ~591 indirect, ~0 direct | -11 (vs ctl4) to -62 ms (vs ctl3), pooled -26 | no (ctl3 vs ctl4 alone = 29 ms) | not seen (locked, 0 captures) |

Read: RT skip is no upper bound (skipping changes host work: submit `deferred` rose to ~185 ms from ~50-64).
ML: upper bound somewhere in 0..~140 ms/frame; needs a repeat with a stable machine or an in-run switch.
Resolve: no frame-time gain shown; disp-prep (CPU record) fell 57-64 ms vs locked controls, wait -5 ms.

## Method
- exe coverage/victory-main.exe, seed perdraw/seed, save 5k6/seed-data, play7, AB=20 STAGES=1, to world+1100; runner `skipbound/run.sh NAME [rt|ml|resolve]`, lists `skipbound/*.list`.
- The switch is fixed at pipeline creation (host pipeline never made), so **not stageable in-run**: separate bracketed runs.
- ML list = every compute-names.tsv entry families.py classes "ML tensor ops" (49; 23 appear in ranked.tsv). All lists fit the env var.
- Skipped counts: indirect = drawcost `dropped` minus 19 baseline; direct = dropframe `dropped_total`/frame minus 20 baseline.
- Matching: `skipbound/skb.py BASES ARM...`: heavy (>=4000 draws) periods after COMPILE END, +/-10 frames, 10% draw tolerance (compare-v2 rule).

## Conditions (important)
- Screen locked and display off from 14:12:58Z (mid skb-ml, about world+450). cov-*, skb-rt: display on. skb-ml: mixed. ctl3, resolve, ctl4: locked, window captures fail.
- mediaanalysisd ~100% CPU at the start of rt, ml, ctl3, resolve; Claude Helper 55-160% in several. AC power; no thermal warning at start of rt.

## Heavy-period medians (per run)
| run (start Z) | per-present ms >=4000 | DC ms | fence wait | submit prepare | disp-prep | dispatches run |
|---|---|---|---|---|---|---|
| cov-story2 ctl (13:11) | 196 | 195 | 77 | 90 | 137 | 2926 |
| cov-ctl2 ctl (13:53) | 256 | 258 | 88 | 139 | 150 | 3090 |
| skb-rt (14:01) | 323 | 317 | 77 | 225 | 104 | 2462 |
| skb-ml (14:09) | 188 | 188 | 79 | 86 | 107 | 2029 |
| skb-ctl3 ctl (14:15) | 304 | 323 | 106 | 183 | 185 | 3283 |
| skb-resolve (14:24) | 296 | 282 | 104 | 155 | 123 | 2552 |
| skb-ctl4 ctl (14:32) | 297 | 297 | 107 | 143 | 194 | 3239 |

## Matched pairs, 10% tolerance (arm - control; ms/frame)
| comparison | pairs, faster | frame | wait | prepare | disp-prep | dispatches run |
|---|---|---|---|---|---|---|
| rt vs cov-ctl2+story2 | 19, 0 | +109 | -7 | +123 | -51 | -757 |
| rt vs ctl3 | 22, 9 | +15 | -27 | +76 | -80 | -742 |
| ml vs ctl3 | 13, 12 | -151 | -33 | -93 | -66 | -997 |
| ml vs ctl4 | 12, 12 | -131 | -30 | -73 | -80 | -1181 |
| ml vs ctl3+ctl4 | 25, 24 | -142 | -33 | -86 | -74 | -1089 |
| resolve vs ctl3+ctl4 | 23, 17 | -26 | -7 | -8 | -57 | -565 |
| resolve vs ctl4 | 10, 7 | -11 | -7 | -2 | -60 | -495 |
| ctl3 vs ctl4 (noise) | 23, 5 | +29 | -1 | +30 | -9 | -56 |
| ctl3 vs cov-story2 (noise) | 10, 0 | +138 | +29 | +95 | +46 | +167 |

## Run health
All 5 runs: driver rc=0, game rc=0, no crash/hang/new dump, gpu-reaper --check rc=0; at the end no victory process, no slot.lock.
Free disk 30-32 GiB; each run's cache deleted. skb-resolve had one 7.7 s frame. Captures: mactrack2/shots/skb-*.
