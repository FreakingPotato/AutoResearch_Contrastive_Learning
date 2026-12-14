# Observed exploration validation within 5,400 seconds

Each training seed contributes its highest actually scored step within the cumulative checkpoint main-clock budget.
The 5,400-second comparison, including A as a reference, is post hoc. It uses the existing C=1 validation probe.

| Method | Seed 0 steps | Seed 1 steps | Seed 0 used / unused, s | Seed 1 used / unused, s | Seed 0 z | Seed 1 z | Mean z | Δ vs B0 | Δ vs A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 2,700 | 2,700 | 4890.0 / 510.0 | 4973.0 / 427.0 | 0.852506 | 0.841088 | 0.846797 | +0.000000 | -0.053517 |
| A | 2,700 | 2,700 | 4944.7 / 455.3 | 4908.2 / 491.8 | 0.919381 | 0.881246 | 0.900314 | +0.053517 | +0.000000 |
| B | 2,700 | 2,700 | 4948.6 / 451.4 | 4909.4 / 490.6 | 0.888990 | 0.745588 | 0.817289 | -0.029508 | -0.083025 |
| D | 900 | 900 | 1595.0 / 3805.0 | 1588.5 / 3811.5 | 0.526563 | 0.519094 | 0.522828 | -0.323969 | -0.377485 |
| E | 4,500 | 4,500 | 5304.7 / 95.3 | 5294.8 / 105.2 | 1.055859 | 1.083110 | 1.069485 | +0.222688 | +0.169171 |
| F | 2,700 | 2,700 | 4808.3 / 591.7 | 4752.4 / 647.6 | 0.924360 | 0.825580 | 0.874970 | +0.028173 | -0.025344 |
| G | 2,700 | 2,700 | 2915.6 / 2484.4 | 2917.2 / 2482.8 | 0.788453 | 0.810803 | 0.799628 | -0.047169 | -0.100685 |

Each mean uses two training seeds. The [score and checkpoint audit](observed-budget-5400.json) contains split, source and per-seed contrasts.
