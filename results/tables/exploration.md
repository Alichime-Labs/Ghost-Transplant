# Exploratory variants (not pre-registered, not used for any decision)

Seeds: [101, 102]. Lambda fixed at the value selected for g on dev seeds (0.1).

| variant | median steps | per-seed | B@0 (mean) | A@0 (mean) | A final (mean) |
|---|---|---|---|---|---|
| l0_attn | 238 | [270, 205] | 100.0 | 0.0 | 90.7 |
| l0_mlp | 265 | [315, 215] | 100.0 | 0.0 | 90.9 |
| l1_mlp | 268 | [320, 215] | 100.0 | 0.0 | 94.1 |
| l1_attn | 278 | [330, 225] | 100.0 | 0.0 | 91.0 |
| top10 | 278 | [305, 250] | 100.0 | 0.0 | 94.4 |
| top25 | 290 | [295, 285] | 100.0 | 0.0 | 93.5 |
| orth | 325 | [420, 230] | 100.0 | 0.0 | 91.6 |
| ref R (same seeds) | 265 | [310, 220] | | | |
| ref g (same seeds) | 272 | [310, 235] | | | |
| ref gX (same seeds) | 318 | [320, 315] | | | |
| ref gnull (same seeds) | 272 | [240, 305] | | | |
| ref noise (same seeds) | 265 | [240, 290] | | | |

