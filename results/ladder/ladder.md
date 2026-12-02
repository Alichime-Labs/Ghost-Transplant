# Ladder results (v2, seeds 301-310)

Each row compares the variant with the controls on the same seeds (paired bootstrap,
10,000 resamples over seeds). Median ratio < 1 means the variant needs fewer steps to
relearn A. Censored runs count as 500 steps. A@0 is running-sum accuracy right after the
transplant; B@0 drop is the add-3 accuracy lost at that moment.

| variant | median steps | n | A@0 (pp) | B@0 drop (pp) | vs R | vs noise | vs gX | vs gnull |
|---|---|---|---|---|---|---|---|---|
| g at the preregistered lambda | 120 | 10 | 0.0 | -31.2 | 0.42 (0.33-0.50) | 0.41 (0.30-0.49) | 0.46 (0.39-0.50) | 0.32 (0.30-0.39) |
| noise at the preregistered lambda | 290 | 10 | 0.0 | -0.1 | 1.03 (0.93-1.39) | - | 1.12 (0.94-1.62) | 0.78 (0.69-1.11) |
| gX at the preregistered lambda | 260 | 10 | 0.0 | -0.1 | 0.92 (0.77-1.08) | 0.90 (0.63-1.06) | - | 0.70 (0.64-0.82) |
| gnull at the preregistered lambda | 370 | 10 | 0.0 | +0.0 | 1.31 (1.09-1.46) | 1.28 (0.89-1.44) | 1.42 (1.23-1.57) | - |
| g at the v1-inherited lambda 0.1 | 278 | 10 | 0.0 | +0.0 | 0.98 (0.81-1.07) | 0.84 (0.67-1.14) | 0.90 (0.78-1.00) | 0.83 (0.72-0.99) |
| noise at the v1-inherited lambda 0.2 | 330 | 10 | 0.0 | +0.0 | 1.17 (0.92-1.38) | - | 1.06 (0.85-1.24) | 0.99 (0.74-1.25) |
| gX at the v1-inherited lambda 0.1 | 310 | 10 | 0.0 | +0.0 | 1.10 (0.96-1.17) | 0.94 (0.81-1.19) | - | 0.93 (0.81-1.15) |
| gnull at the v1-inherited lambda 0.35 | 335 | 10 | 0.0 | -0.4 | 1.19 (0.96-1.37) | 1.02 (0.81-1.35) | 1.08 (0.87-1.23) | - |
| R (no transplant) | 282 | 10 | 0.0 | +0.0 | - | 0.86 (0.73-1.09) | 0.91 (0.86-1.04) | 0.84 (0.73-1.04) |
| g at matched lambda 0.25 | 270 | 10 | 0.0 | -0.0 | 0.96 (0.74-1.17) | 0.89 (0.71-1.16) | 1.04 (0.83-1.11) | 0.73 (0.58-0.87) |
| noise at matched lambda 0.25 | 302 | 10 | 0.0 | +0.0 | 1.07 (0.90-1.27) | - | 1.16 (0.94-1.41) | 0.82 (0.65-1.06) |
| gX at matched lambda 0.25 | 260 | 10 | 0.0 | -0.1 | 0.92 (0.77-1.08) | 0.86 (0.71-1.08) | - | 0.70 (0.64-0.82) |
| gnull at matched lambda 0.25 | 370 | 10 | 0.0 | +0.0 | 1.31 (1.09-1.46) | 1.22 (0.94-1.53) | 1.42 (1.23-1.58) | - |
| g gated on B direction | 120 | 10 | 0.0 | -31.2 | 0.42 (0.33-0.49) | 0.65 (0.35-0.72) | 0.48 (0.41-0.60) | 0.41 (0.33-0.47) |
| noise gated on B direction | 185 | 10 | 0.0 | -27.9 | 0.65 (0.58-1.11) | - | 0.75 (0.70-1.17) | 0.64 (0.50-1.09) |
| gX gated on B direction | 248 | 10 | 0.0 | -0.0 | 0.88 (0.73-0.97) | 1.34 (0.85-1.43) | - | 0.85 (0.64-0.99) |
| gnull gated on B direction | 290 | 10 | 0.0 | +0.0 | 1.03 (0.94-1.21) | 1.57 (0.92-2.00) | 1.17 (1.02-1.57) | - |
