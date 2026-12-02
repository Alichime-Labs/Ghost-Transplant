# Forgetting dose scan

H_d = A then B for d steps; N_d = C then B for d steps; g_d = H_d - N_d; transplant at
lambda=1.0 into R (C then B, 600 steps, different data).

| dose | H A after B (%) | H relearn steps | g relearn steps | g A@0 (%) | noise steps |
|---|---|---|---|---|---|
| 0 | 100.0 | 5 | 40 | 0.0 | 240 |
| 25 | 0.0 | 30 | 65 | 0.0 | 240 |
| 50 | 0.0 | 90 | 170 | 0.0 | 240 |
| 100 | 0.0 | 80 | 145 | 0.0 | 240 |
| 200 | 0.0 | 80 | 170 | 0.0 | 240 |
| 400 | 0.0 | 140 | 115 | 0.0 | nan |
| 600 | 0.0 | 105 | 130 | 0.0 | nan |
