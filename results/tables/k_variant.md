# Donor-averaged ghosts (declared before the test: K in {3,5}, seeds 101-103)

g_K averages the ghost over K donor pairs, with the same lambda and recipient as the main
run. The K=1 column is the main-run result on the same seeds, for reference.

| seed | ghost | K | steps | B@0 | K=1 steps |
|---|---|---|---|---|---|
| 101 | g | 3 | 300 | 100.0 | 310 |
| 101 | g | 5 | 310 | 100.0 | 310 |
| 101 | gX | 3 | 385 | 100.0 | 320 |
| 101 | gX | 5 | 285 | 100.0 | 320 |
| 101 | gnull | 3 | 265 | 100.0 | 240 |
| 101 | gnull | 5 | 265 | 100.0 | 240 |
| 102 | g | 3 | 230 | 100.0 | 235 |
| 102 | g | 5 | 205 | 100.0 | 235 |
| 102 | gX | 3 | 220 | 100.0 | 315 |
| 102 | gX | 5 | 230 | 100.0 | 315 |
| 102 | gnull | 3 | 230 | 100.0 | 305 |
| 102 | gnull | 5 | 210 | 100.0 | 305 |
| 103 | g | 3 | 205 | 100.0 | 250 |
| 103 | g | 5 | 220 | 100.0 | 250 |
| 103 | gX | 3 | 245 | 100.0 | 310 |
| 103 | gX | 5 | 360 | 100.0 | 310 |
| 103 | gnull | 3 | 200 | 100.0 | 270 |
| 103 | gnull | 5 | 190 | 100.0 | 270 |

| ghost | K | median steps | median K=1 steps | ratio |
|---|---|---|---|---|
| g | 3 | 230 | 250 | 0.92 |
| g | 5 | 220 | 250 | 0.88 |
| gX | 3 | 245 | 315 | 0.78 |
| gX | 5 | 285 | 315 | 0.90 |
| gnull | 3 | 230 | 270 | 0.85 |
| gnull | 5 | 210 | 270 | 0.78 |

