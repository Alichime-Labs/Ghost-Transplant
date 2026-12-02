# Confirmation on fresh seeds (v2)

H1 as pre-registered: R + lambda*g needs at least 20% fewer median steps than each of R,
norm-matched noise, g_X and g_null (95% CI of the median ratio excludes 1.0 for all four),
and B accuracy at step 0 drops by at most 5 points. Holm correction over the four
step comparisons; p-values from a paired sign-flip permutation test on the mean log ratio.

## Block 401-410

| condition | n | median steps | mean | censored | A@0 (pp) | B@0 (pp) | B@0 drop vs R |
|---|---|---|---|---|---|---|---|
| R | 10 | 298 | 300.5 | 0 | 0.0 | 100.0 | +0.0 |
| g | 10 | 132 | 148.0 | 0 | 0.0 | 52.2 | -47.8 |
| noise | 10 | 260 | 271.0 | 0 | 0.0 | 100.0 | -0.0 |
| gX | 10 | 250 | 268.5 | 0 | 0.0 | 100.0 | +0.0 |
| gnull | 10 | 268 | 279.0 | 0 | 0.0 | 99.5 | -0.5 |
| H_tp | 10 | 225 | 217.5 | 0 | 0.0 | 88.0 | -12.0 |
| gA0.5 | 10 | 180 | 169.0 | 0 | 0.0 | 90.4 | -9.6 |
| gA0.75 | 10 | 122 | 127.0 | 0 | 0.0 | 64.3 | -35.7 |
| gA1.5 | 10 | 208 | 221.5 | 1 | 0.0 | 14.7 | -85.3 |

| comparison | median ratio (95% CI) | raw p | Holm p |
|---|---|---|---|
| g / R | 0.466 (0.375-0.586) | 0.0022 | 0.0078 |
| g / noise | 0.499 (0.453-0.577) | 0.0022 | 0.0078 |
| g / gX | 0.546 (0.429-0.670) | 0.0043 | 0.0078 |
| g / gnull | 0.527 (0.417-0.636) | 0.0019 | 0.0078 |

B@0 drop of g vs R: -47.8 pp. H1 without the B clause: PASS. H1 as pre-registered (with the B clause): FAIL.

Transplanting the donor model H itself (same per-tensor norms, same lambda, same batches): median 225 steps vs 132 for the ghost; g/H_tp median ratio 0.622 (0.572-0.801), p = 0.0069.

## Block 411-420

| condition | n | median steps | mean | censored | A@0 (pp) | B@0 (pp) | B@0 drop vs R |
|---|---|---|---|---|---|---|---|

