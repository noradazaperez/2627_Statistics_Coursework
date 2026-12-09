# Signature pricing: replication and extension

Code for our report on Lyons, Nejad & Pérez Arribas (2019), *Numerical method for model-free pricing of exotic derivatives in discrete time using rough path signatures*.

## Files

| file | what it does |
|---|---|
| `sigpricing.py` | Core library: lead-lag transform, signatures, path simulators (Black–Scholes, Hull–White, GARCH, rough vol), payoffs, the two regressions, ridge calibration with cross-validation |
| `run_replication.py` | Replicates the paper's Table 1 and Figure 2 (plain least squares) |
| `run_extension.py` | Our extension: OLS vs ridge vs ridge-to-prior, noisy prices, Asian/lookback test, 5 seeds |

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
