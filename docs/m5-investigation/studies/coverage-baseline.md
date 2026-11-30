# Coverage and switch trials: deployed main f82360fb (exe b03cdc02...), 2026-11-29 13:02-13:59Z

Mac on AC, lowpowermode 0, no thermal warning (checked mid-session). Exe copy `victory-main.exe`. One run at a time via `lights2/drive-binds.py`,
AB=20; all 8 runs rc=0, no new crash dumps, no game left running, slot.lock gone, `gpu-reaper.sh --check` 0 after each.
Disk free 32-33 GiB. My runs' `cache` dirs deleted. Target 33.33 ms/frame: **missed in every scene.**

## 1. Saves and routes (paths under mactrack2/)
| save | paths | starts in |
|---|---|---|
| A story (SARC0015, Player v8) | `5k6/seed-data` (default); identical: `{play7,batch,fsr720,fsr720b,mergeprotect,pages,prepare,prepare2,protect,protect-late,ram,scarlett,whitearms}/seed-data`, `poolfix/seed-data-story-save`, `playv4/saves-backup/playv4-2-data` | prison: yard (letterboxed), then cell |
| B intro (no SARC0015, Player v7) | `poolfix/seed-data-intro`; identical: `drawcost/seed-data`, `verify-full/seed-data`, `poolclock/seed-data-intro`, `playv4/seed-data` | opening cutscene and credits |
| C live (Player v10, 11-28) | `data` | prison yard, then cell |
| post-run copies (unmeasured) | `*/NAME/data`, `lights2/*/data`, each modified by its run (e.g. poolclock-1/2, pool2-1, drawcost/dc-3 have larger saves) | not known from notes checked |

`measure/`, `verify2/`, `verify3/` showed no separate seed-data in my search (they have their own drive scripts / route files).
Routes in drive-binds: `play7` (frame-timed holds from world+498 to about +2980; runs to +1100 use the first 9) and `none`; live holds via `lights2/binds-cmd.txt`. Other lanes' `*/drive*.py` carry their own routes (not inventoried).
Caches used: `lights2/perdraw/seed` (warm for main, compile end world+0). The brief's `inline-cbv-16-play7/cache` is NOT warm for main (see cov-story).

## 2/3. Per-PRESENT frame times after COMPILE END (consecutive `dropframe` log timestamps; draws = delta drawn_total)

### cov-story
cache seed=lights2/inline-cbv-16-play7/cache
VICTORY_DRAWCOST_STAGES=1 
```
cov-story: world frame 3410, last frame 4512, dropframe lines 4512, compile end world+254.9 s
quiet (after COMPILE END): n=418 median=217.0 p90=324.7 p99=583.6 worst=826.7 ms within33.33=0.0% draws=294-9794 (med 4356) shortfall(median)=183.7 ms
quiet, >=4000 draws: n=259 median=248.7 p90=333.8 p99=491.3 worst=826.7 ms within33.33=0.0% draws=4022-9794 (med 4751) shortfall(median)=215.4 ms
quiet, <4000 draws: n=159 median=176.6 p90=264.5 p99=694.1 worst=719.6 ms within33.33=0.0% draws=294-3988 (med 2245) shortfall(median)=143.3 ms
compiler-active: n=684 median=281.0 p90=761.8 p99=1043.2 worst=1430.0 ms within33.33=1.2% draws=0-10091 (med 4394) shortfall(median)=247.7 ms
worst quiet frames (w+, ms, draws): [(1049, 827, 4618), (979, 720, 2374), (976, 703, 2730), (1050, 687, 3848), (830, 595, 5047)]
DC st0 >=4000 quiet periods: n=12 median 228 ms, draws med 4654
```
noise: Claude Helper (Renderer) 81% at start, 103% after

### cov-story2
cache seed=lights2/perdraw/seed
VICTORY_DRAWCOST_STAGES=1 
```
cov-story2: world frame 3064, last frame 4166, dropframe lines 4166, compile end world+0.0 s
quiet (after COMPILE END): n=1102 median=176.2 p90=247.0 p99=359.9 worst=1634.8 ms within33.33=0.2% draws=0-7163 (med 3471) shortfall(median)=142.9 ms
quiet, >=4000 draws: n=473 median=196.3 p90=257.0 p99=302.0 worst=689.2 ms within33.33=0.0% draws=4045-7163 (med 4510) shortfall(median)=162.9 ms
quiet, <4000 draws: n=629 median=141.4 p90=230.4 p99=432.7 worst=1634.8 ms within33.33=0.3% draws=0-3994 (med 1539) shortfall(median)=108.0 ms
compiler-active: no frames
worst quiet frames (w+, ms, draws): [(368, 1635, 2273), (326, 1186, 1535), (410, 897, 1121), (40, 772, 2950), (411, 689, 7163)]
DC st0 >=4000 quiet periods: n=24 median 194 ms, draws med 4538
```
noise (>50% CPU, at start/end): fseventsd 85.4%; Claude Helper (Renderer) 80.1%; Claude Helper (Renderer) 131.8%; 

### cov-intro
cache seed=lights2/perdraw/seed
VICTORY_DRAWCOST_STAGES=1 
```
cov-intro: world frame 2443, last frame 5448, dropframe lines 5448, compile end world+0.6 s
quiet (after COMPILE END): n=3005 median=136.9 p90=265.2 p99=452.9 worst=2025.9 ms within33.33=0.6% draws=0-11868 (med 1026) shortfall(median)=103.6 ms
quiet, >=4000 draws: n=80 median=281.1 p90=437.4 p99=894.3 worst=942.6 ms within33.33=0.0% draws=4011-11868 (med 4713) shortfall(median)=247.8 ms
quiet, <4000 draws: n=2925 median=133.7 p90=256.0 p99=435.0 worst=2025.9 ms within33.33=0.6% draws=0-3987 (med 997) shortfall(median)=100.3 ms
compiler-active: no frames
worst quiet frames (w+, ms, draws): [(2749, 2026, 700), (84, 1322, 1995), (2003, 943, 5179), (2020, 881, 6856), (1, 766, 206)]
DC st0 >=4000 quiet periods: n=1 median 309 ms, draws med 4462
```
noise (>50% CPU, at start/end): Claude Helper (Renderer) 153.8%; fseventsd 77.5%; Claude Helper (Renderer) 64.3%; 

### cov-live
cache seed=lights2/perdraw/seed
VICTORY_DRAWCOST_STAGES=1 
```
cov-live: world frame 2648, last frame 3752, dropframe lines 3752, compile end world+0.0 s
quiet (after COMPILE END): n=1104 median=169.0 p90=290.4 p99=479.4 worst=1216.6 ms within33.33=0.0% draws=0-11768 (med 2266) shortfall(median)=135.6 ms
quiet, >=4000 draws: n=239 median=258.5 p90=358.4 p99=585.2 worst=1216.6 ms within33.33=0.0% draws=4027-11768 (med 5136) shortfall(median)=225.1 ms
quiet, <4000 draws: n=865 median=150.8 p90=243.2 p99=381.1 worst=1057.6 ms within33.33=0.0% draws=0-3983 (med 1787) shortfall(median)=117.5 ms
compiler-active: no frames
worst quiet frames (w+, ms, draws): [(14, 1217, 4219), (423, 1058, 3720), (2, 867, 4287), (248, 683, 1596), (422, 618, 1360)]
DC st0 >=4000 quiet periods: n=9 median 253 ms, draws med 5051
```
noise (>50% CPU, at start/end): Claude Helper (Renderer) 109.4%; fseventsd 84.5%; Claude Helper (Renderer) 90.2%; 

### cov-gather
cache seed=lights2/perdraw/seed
VICTORY_CLAMP_GATHER=ab1 VICTORY_DRAWCOST_STAGES=2 
```
cov-gather: world frame 2994, last frame 4099, dropframe lines 4099, compile end world+1.1 s
quiet (after COMPILE END): n=1101 median=193.1 p90=300.6 p99=448.6 worst=1233.4 ms within33.33=0.0% draws=0-8177 (med 3605) shortfall(median)=159.8 ms
quiet, >=4000 draws: n=497 median=228.7 p90=315.1 p99=443.5 worst=1213.8 ms within33.33=0.0% draws=4002-8177 (med 4818) shortfall(median)=195.4 ms
quiet, <4000 draws: n=604 median=155.3 p90=247.9 p99=447.3 worst=1233.4 ms within33.33=0.0% draws=0-3960 (med 1418) shortfall(median)=122.0 ms
compiler-active: n=4 median=272.1 p90=349.6 p99=349.6 worst=349.6 ms within33.33=0.0% draws=0-2813 (med 1810) shortfall(median)=238.8 ms
worst quiet frames (w+, ms, draws): [(359, 1233, 1329), (405, 1214, 7330), (404, 1190, 1016), (501, 743, 5922), (48, 729, 6522)]
DC st0 >=4000 quiet periods: n=12 median 223 ms, draws med 4392
```
noise (>50% CPU, at start/end): Claude Helper (Renderer) 121.8%; mediaanalysisd 54.4%; Claude Helper (Renderer) 102.0%; 

### cov-heapw
cache seed=lights2/perdraw/seed
VICTORY_DRAWCOST_STAGES=1 VICTORY_HEAP_WORKER=1 
```
cov-heapw: world frame 3023, last frame 4127, dropframe lines 4127, compile end world+0.0 s
quiet (after COMPILE END): n=1104 median=190.3 p90=293.9 p99=453.1 worst=1036.2 ms within33.33=0.0% draws=0-7930 (med 3360) shortfall(median)=156.9 ms
quiet, >=4000 draws: n=351 median=242.0 p90=345.6 p99=565.1 worst=772.8 ms within33.33=0.0% draws=4002-7930 (med 4975) shortfall(median)=208.7 ms
quiet, <4000 draws: n=753 median=168.0 p90=264.3 p99=402.3 worst=1036.2 ms within33.33=0.0% draws=0-3994 (med 2247) shortfall(median)=134.6 ms
compiler-active: no frames
worst quiet frames (w+, ms, draws): [(398, 1036, 3795), (965, 773, 4398), (1049, 768, 5693), (1050, 724, 4516), (1082, 633, 5694)]
DC st0 >=4000 quiet periods: n=15 median 243 ms, draws med 4909
```
noise (>50% CPU, at start/end): Claude Helper (Renderer) 54.8%; Claude Helper (Renderer) 84.9%; 

### cov-720
cache seed=lights2/perdraw/seed
VICTORY_DRAWCOST_STAGES=1 VICTORY_OUTPUT=1280x720 
```
cov-720: world frame 3078, last frame 4180, dropframe lines 4180, compile end world+0.0 s
quiet (after COMPILE END): n=1084 median=250.4 p90=398.5 p99=672.1 worst=1722.2 ms within33.33=0.1% draws=0-8796 (med 3358) shortfall(median)=217.1 ms
quiet, >=4000 draws: n=448 median=304.6 p90=442.0 p99=768.6 worst=1722.2 ms within33.33=0.0% draws=4002-8796 (med 4852) shortfall(median)=271.3 ms
quiet, <4000 draws: n=636 median=213.7 p90=334.7 p99=599.0 worst=780.6 ms within33.33=0.2% draws=0-3994 (med 2296) shortfall(median)=180.4 ms
compiler-active: n=18 median=278.4 p90=687.5 p99=921.5 worst=955.3 ms within33.33=0.0% draws=222-1847 (med 1032) shortfall(median)=245.1 ms
worst quiet frames (w+, ms, draws): [(270, 1722, 7364), (2, 1358, 4353), (11, 1018, 6520), (181, 967, 5024), (187, 848, 5254)]
DC st0 >=4000 quiet periods: n=22 median 294 ms, draws med 4596
```
noise (>50% CPU, at start/end): fseventsd 85.9%; Claude Helper (Renderer) 55.1%; Claude Helper (Renderer) 62.0%; 

### cov-ctl2
cache seed=lights2/perdraw/seed
VICTORY_DRAWCOST_STAGES=1 
```
cov-ctl2: world frame 2868, last frame 3972, dropframe lines 3972, compile end world+0.0 s
quiet (after COMPILE END): n=1104 median=200.5 p90=321.4 p99=622.0 worst=3424.1 ms within33.33=0.0% draws=0-10188 (med 2644) shortfall(median)=167.1 ms
quiet, >=4000 draws: n=448 median=256.1 p90=357.9 p99=589.1 worst=1170.0 ms within33.33=0.0% draws=4021-10188 (med 4820) shortfall(median)=222.8 ms
quiet, <4000 draws: n=656 median=159.5 p90=262.4 p99=646.4 worst=3424.1 ms within33.33=0.0% draws=0-3953 (med 1764) shortfall(median)=126.1 ms
compiler-active: no frames
worst quiet frames (w+, ms, draws): [(441, 3424, 0), (440, 1170, 10188), (442, 1097, 4950), (2, 1065, 4409), (368, 979, 3771)]
DC st0 >=4000 quiet periods: n=21 median 258 ms, draws med 4752
```
noise (>50% CPU, at start/end): mediaanalysisd 90.9%; deleted 83.4%; Claude Helper (Renderer) 77.3%; BackgroundShortcutRunner 60.2%; Claude Helper (Renderer) 59.0%; 

cov-story noise also: corespotlightd 83%, fseventsd 80% after the run.
cov-story = brief's cache: effectively cold (compiling to world+254 s), picture came out dark (interior unlit). Do not use as baseline.
cov-intro data: `--data poolfix/seed-data-intro --route none --until-frames 3000`; cov-live: `--data data --route play7`.

## Draw-matched comparisons (heavy DC periods >=4000 draws; compare-v2 method, world window widened from 5 to 10 frames because DC phase differs per run)
```
cov-story2 st0 vs inline-cbv-control, draw tol 5%: 24 pairs
  median delta +4.0 ms, faster 9/24 | medians arm 194 base 193 ms | draws arm 4538 base 4502
cov-story2 st0 vs inline-cbv-control, draw tol 10%: 24 pairs
  median delta +4.0 ms, faster 9/24 | medians arm 194 base 193 ms | draws arm 4538 base 4502
cov-gather stage1 vs adjacent stage0, draw tol 5%: 10 pairs
  median delta -1.0 ms, faster 5/10 | medians arm 210 base 212 ms | draws arm 4702 base 4796
cov-gather stage1 vs adjacent stage0, draw tol 10%: 12 pairs
  median delta +1.0 ms, faster 6/12 | medians arm 221 base 212 ms | draws arm 4734 base 4472
  stage 0: n=12 median 223 ms, draws 4392
  stage 1: n=12 median 221 ms, draws 4734
cov-gather st1 vs cov-story2, draw tol 5%: 3 pairs
  median delta +12.0 ms, faster 1/3 | medians arm 207 base 195 ms | draws arm 4466 base 4400
cov-gather st1 vs cov-story2, draw tol 10%: 6 pairs
  median delta +25.5 ms, faster 1/6 | medians arm 219 base 194 ms | draws arm 4568 base 4494
cov-gather st1 vs cov-ctl2, draw tol 5%: 5 pairs
  median delta +13.0 ms, faster 2/5 | medians arm 256 base 237 ms | draws arm 4937 base 5023
cov-gather st1 vs cov-ctl2, draw tol 10%: 7 pairs
  median delta -10.0 ms, faster 4/7 | medians arm 256 base 237 ms | draws arm 5148 base 5023
cov-heapw st0 vs cov-story2, draw tol 5%: 1 pairs
  median delta -1.0 ms, faster 1/1 | medians arm 203 base 204 ms | draws arm 4790 base 4593
cov-heapw st0 vs cov-story2, draw tol 10%: 6 pairs
  median delta +24.5 ms, faster 1/6 | medians arm 220 base 200 ms | draws arm 4730 base 4599
cov-heapw st0 vs cov-ctl2, draw tol 5%: 4 pairs
  median delta -22.0 ms, faster 3/4 | medians arm 227 base 250 ms | draws arm 4855 base 4934
cov-heapw st0 vs cov-ctl2, draw tol 10%: 11 pairs
  median delta -13.0 ms, faster 8/11 | medians arm 249 base 262 ms | draws arm 4920 base 4773
cov-720 st0 vs cov-story2, draw tol 5%: 1 pairs
  median delta +190.0 ms, faster 0/1 | medians arm 382 base 192 ms | draws arm 4703 base 4621
cov-720 st0 vs cov-story2, draw tol 10%: 6 pairs
  median delta +133.0 ms, faster 0/6 | medians arm 336 base 193 ms | draws arm 4466 base 4618
cov-720 st0 vs cov-ctl2, draw tol 5%: 7 pairs
  median delta +44.0 ms, faster 1/7 | medians arm 266 base 234 ms | draws arm 4615 base 4675
cov-720 st0 vs cov-ctl2, draw tol 10%: 8 pairs
  median delta +23.5 ms, faster 2/8 | medians arm 266 base 240 ms | draws arm 4608 base 4763
cov-gather st0 vs cov-story2, draw tol 5%: 3 pairs
  median delta +11.0 ms, faster 1/3 | medians arm 200 base 197 ms | draws arm 4378 base 4399
cov-gather st0 vs cov-story2, draw tol 10%: 6 pairs
  median delta +15.5 ms, faster 2/6 | medians arm 208 base 196 ms | draws arm 4248 base 4592
cov-ctl2 st0 vs cov-story2, draw tol 5%: 3 pairs
  median delta +23.0 ms, faster 0/3 | medians arm 211 base 191 ms | draws arm 4773 base 4593
cov-ctl2 st0 vs cov-story2, draw tol 10%: 8 pairs
  median delta +35.5 ms, faster 0/8 | medians arm 228 base 192 ms | draws arm 4743 base 4590
```

## Verdicts
- Noise floor: identical config repeated (cov-story2 -> cov-ctl2) moved +23 to +36 ms on matched periods and 196 -> 256 ms on heavy per-present median. Separate-run deltas below about 40-60 ms are not resolvable; the first baseline (matches the 193 ms control) was the quiet one. ctl2 ended with mediaanalysisd/deleted/BackgroundShortcutRunner busy.
- CLAMP_GATHER=1: no gain. Within-run staged A/B -1.0 ms (10 pairs, 5 faster) / +1.0 ms (12 pairs, 6 faster). Dispatches ~800 -> ~36/frame confirms it ran. Picture correct.
- HEAP_WORKER=1: reject. Picture broken (large black textures: bunks, yard ground; shots/cov-heapw/t00236-turn-room-end.png, t00224). Speed +24.5 ms vs story2 (1/6 faster), -13 ms vs ctl2 (8/11): inside noise. Worker busy ~160-170 ms/frame.
- OUTPUT=1280x720 (patch logged, render scale 0.5): no gain, likely worse: +133 ms vs story2 (0/6), +23.5 to +44 ms vs ctl2 (1/7, 2/8). Heavy host lines: GPU 90 vs 80 ms, preparing 183 vs 91 ms (copies 105 vs 57), so the cost is CPU-side. Picture correct. Single run.
- Pictures viewed: story2, gather, 720 and live captures correct apart from line streaks on the cell wall in some live/720 captures (binds.md lists hair-strand streaks as pre-existing); intro is dim in places. cov-ctl2 shots not viewed.
- Heaviest: peak draws = intro cutscene (11,868; heavy-frame median 281 ms but only 80 frames); heaviest sustained = live save (w+600-799 med 244 ms). Trials ran on story save A because it has the repeatable control and more heavy periods (24 vs 9).
