# Ladder results (v2, seeds 301-310)

Each row compares the variant with the controls on the same seeds (paired bootstrap,
10,000 resamples over seeds). Median ratio < 1 means the variant needs fewer steps to
relearn A. Censored runs count as 500 steps. A@0 is running-sum accuracy right after the
transplant; B@0 drop is the add-3 accuracy lost at that moment.

| variant | median steps | n | A@0 (pp) | B@0 drop (pp) | vs R | vs noise | vs gX | vs gnull |
|---|---|---|---|---|---|---|---|---|
| plain g (selected lambda) | 278 | 10 | 0.0 | +0.0 | 0.98 (0.80-1.07) | 0.84 (0.67-1.13) | 0.90 (0.78-1.00) | 0.83 (0.72-1.00) |
| plain noise (selected lambda) | 330 | 10 | 0.0 | +0.0 | 1.17 (0.92-1.38) | - | 1.06 (0.85-1.24) | 0.99 (0.74-1.24) |
| plain gX (selected lambda) | 310 | 10 | 0.0 | +0.0 | 1.10 (0.96-1.17) | 0.94 (0.81-1.18) | - | 0.93 (0.81-1.15) |
| plain gnull (selected lambda) | 335 | 10 | 0.0 | -0.4 | 1.19 (0.96-1.37) | 1.02 (0.80-1.35) | 1.08 (0.87-1.23) | - |
| R (no transplant) | 282 | 10 | 0.0 | +0.0 | - | 0.86 (0.73-1.09) | 0.91 (0.86-1.03) | 0.84 (0.73-1.04) |
