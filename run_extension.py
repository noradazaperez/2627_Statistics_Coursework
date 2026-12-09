"""Extension experiments for the report.

E1  Regularised Stage-2 calibration (ridge, lambda by 5-fold CV), with and
    without shrinkage towards a Black-Scholes prior expected signature.
    Two ridge variants: the original one (all coordinates penalised, raw
    columns) and the corrected one (known coordinates fixed, standardised
    columns).
E2  Robustness to noisy benchmark prices (relative noise, like a bid-ask spread).
E3  Out-of-family test: Asian and lookback options, not among the traded types.
All experiments repeated over several random seeds (mean, sd and median reported).
"""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sigpricing as sp

SEEDS = [int(s) for s in sys.argv[1:]] or [1, 2, 3, 4, 5]
NOISE = [0.0, 0.005, 0.01, 0.02, 0.05]
N_NOISE_DRAWS = 10
MODEL_NAME = "Hull-White"
N_TRAIN = 10_000      # Black-Scholes paths for regression 1
N_MC = 100_000        # Monte Carlo paths for "market" prices
N_ORACLE = 20_000     # market paths for the true expected signature


def methods(L, P, E_bs):
    return {
        "OLS (min-norm)": sp.calibrate(L, P),
        "Ridge (CV)": sp.ridge_cv(L, P)[0],
        "Ridge to BS prior (CV)": sp.ridge_cv(L, P, E0=E_bs)[0],
        "Ridge, fixed+std (CV)": sp.ridge_cv_fixed(L, P)[0],
        "Ridge to BS prior, fixed+std (CV)": sp.ridge_cv_fixed(L, P, E0=E_bs)[0],
    }


def one_seed(seed, model):
    rng = np.random.default_rng(seed)
    F = sp.make_specs(rng)
    V = sp.make_specs(rng, vanilla_only=True)
    G = sp.make_specs(rng)
    O = sp.make_out_of_family_specs(rng)
    specs = F + V + G + O
    iF, iV, iG, iO = slice(0, 100), slice(100, 200), slice(200, 300), slice(300, 350)
    # test options that are not Europeans (G contains 25 Europeans)
    iG_exo = np.array([200 + i for i, s in enumerate(G) if sp.spec_family(s) != "european"])

    X_bs = sp.sim_black_scholes(N_TRAIN, rng)
    S_bs = sp.signatures(X_bs)
    W = sp.fit_recipes(S_bs, sp.payoffs(X_bs, specs))
    E_bs = S_bs.mean(axis=0)                      # prior: no market data used

    P = sp.mc_prices(model, specs, N_MC, rng)
    E_true = sp.signatures(model(N_ORACLE, rng)).mean(axis=0)
    sub = np.random.default_rng(seed + 100)
    s33 = np.sort(sub.choice(100, 33, replace=False))
    s66 = np.sort(sub.choice(100, 66, replace=False))

    out = {"E1": {}, "E2": {}, "E3": {}}
    # E1: accuracy on the 100 in-family test options, and on the 75 of them
    # that are not Europeans
    settings = {"Vanillas (m=100)": (W[iV], P[iV]),
                "Mixed (m=33)": (W[iF][s33], P[iF][s33]),
                "Mixed (m=66)": (W[iF][s66], P[iF][s66]),
                "Mixed (m=100)": (W[iF], P[iF])}
    for sname, (L, Pf) in settings.items():
        out["E1"][sname] = {m: {"all": sp.metrics(W[iG] @ E, P[iG]),
                                "non-European": sp.metrics(W[iG_exo] @ E, P[iG_exo])}
                            for m, E in methods(L, Pf, E_bs).items()}

    # E2: noisy benchmark prices, mixed m=100
    nrng = np.random.default_rng(seed + 200)
    for d in NOISE:
        acc = {}
        for _ in range(N_NOISE_DRAWS if d > 0 else 1):
            Pn = P[iF] * (1 + d * nrng.standard_normal(100))
            for m, E in methods(W[iF], Pn, E_bs).items():
                acc.setdefault(m, []).append(sp.metrics(W[iG] @ E, P[iG])["MAE"])
        out["E2"][str(d)] = {m: float(np.mean(v)) for m, v in acc.items()}

    # E3: out-of-family (Asian + lookback), calibrated on mixed m=100
    E_all = methods(W[iF], P[iF], E_bs)
    E_all["Oracle (true E)"] = E_true
    out["E3"] = {m: {"in-family": sp.metrics(W[iG] @ E, P[iG]),
                     "out-of-family": sp.metrics(W[iO] @ E, P[iO])}
                 for m, E in E_all.items()}
    return out


if __name__ == "__main__":
    sp.check_known_indices()
    model = sp.MODELS[MODEL_NAME]
    runs = []
    for s in SEEDS:
        print("seed", s, flush=True)
        runs.append(one_seed(s, model))
    with open("extension_raw.json", "w") as f:
        json.dump(runs, f, indent=1, default=float)

    def agg(get):
        """mean, sd and median over seeds (R2 can have heavy outliers)."""
        v = np.array([get(r) for r in runs])
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        return float(np.mean(v)), sd, float(np.median(v))

    print("\nE1: R2 on test options, mean (sd) [median] over seeds")
    print("    'all' = 100 in-family test options; 'non-Eur' = the 75 that are not Europeans")
    for sname in runs[0]["E1"]:
        for m in runs[0]["E1"][sname]:
            a = agg(lambda r: r["E1"][sname][m]["all"]["R2"])
            b = agg(lambda r: r["E1"][sname][m]["non-European"]["R2"])
            mae = agg(lambda r: r["E1"][sname][m]["all"]["MAE"])[0]
            print(f"  {sname:18s} {m:34s} all={a[0]: .4f} ({a[1]:.4f}) [{a[2]: .4f}]"
                  f"  non-Eur={b[0]: .4f} ({b[1]:.4f}) [{b[2]: .4f}]  MAE={mae:.2e}")

    print("\nE2: MAE vs relative price noise (mixed m=100)")
    for d in NOISE:
        print(f"  noise={d:5.3f}", {m: f"{agg(lambda r: r['E2'][str(d)][m])[0]:.2e}"
                                    for m in runs[0]["E2"][str(d)]})

    print("\nE3: in-family vs out-of-family R2 (mixed m=100), mean (sd) [median]")
    for m in runs[0]["E3"]:
        a = agg(lambda r: r["E3"][m]["in-family"]["R2"])
        b = agg(lambda r: r["E3"][m]["out-of-family"]["R2"])
        bm = agg(lambda r: r["E3"][m]["out-of-family"]["MAE"])
        print(f"  {m:34s} in={a[0]: .4f} ({a[1]:.4f})  out={b[0]: .4f} ({b[1]:.4f})"
              f" [{b[2]: .4f}]  outMAE={bm[0]:.2e}")

    # Figure: MAE vs noise
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for m in runs[0]["E2"]["0.0"]:
        ys = [agg(lambda r: r["E2"][str(d)][m])[0] for d in NOISE]
        ax.plot([100 * d for d in NOISE], ys, marker="o", label=m)
    ax.set_yscale("log")
    ax.set_xlabel("Relative noise in benchmark prices (%)")
    ax.set_ylabel("MAE on test options")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig("extension_noise.png", dpi=200)
