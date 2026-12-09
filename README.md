# Signature pricing: replication and extension

Code for our report on Lyons, Nejad & Pérez Arribas (2019), *Numerical method for model-free pricing of exotic derivatives in discrete time using rough path signatures*.

## Files

| file | what it does |
|---|---|
| `sigpricing.py` | Core library: lead-lag transform, signatures, path simulators (Black–Scholes, Hull–White, GARCH, rough vol), payoffs, the two regressions, ridge calibration with cross-validation (original and corrected versions) |
| `run_replication.py` | Replicates the paper's Table 1 and Figure 2 (plain least squares), single run (seed 2026) |
| `run_extension.py` | Our extension: OLS vs ridge vs ridge-to-prior (original and corrected), noisy prices, Asian/lookback test, 5 seeds |

## Corrected ridge calibration

The original ridge (`ridge_cv`) penalises every coordinate of the expected signature equally. That also shrinks the coordinates that are known exactly (level 0 = 1, time-only words = T^n/n!, level-1 price words = 0 by the martingale property), and, because signature levels differ by orders of magnitude, a single λ penalises some levels far more than others. `ridge_cv_fixed` fixes the known coordinates and standardises the remaining columns before applying ridge; `check_known_indices()` verifies at start-up that the known coordinates sit where the code expects them in `iisignature`'s ordering.

The test set of every experiment contains 25 European options; both scripts now also report R² on the 75 non-European test options, so that the vanilla-only results are not inflated by test options that vanillas price directly.

## Setup

```
pip install numpy matplotlib
pip install --no-build-isolation iisignature
```

(`--no-build-isolation` lets `iisignature` build against your installed numpy.)

## Run

```
python run_replication.py      # about 1 minute
python run_extension.py        # about 5 minutes (5 seeds)
python run_extension.py 1      # a single seed, about 1 minute
```

`run_replication.py` writes `replication_results.json` and `replication_fig2.png`.
`run_extension.py` prints the tables used in the report and writes `extension_raw.json` and `extension_noise.png`.

## Acknowledgement

Signatures are computed with the public `iisignature` library (Reizenstein & Graham, 2020, https://github.com/bottler/iisignature). All other code is our own.
