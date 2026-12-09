"""Replicate Table 1 and Figure 2 of Lyons, Nejad & Perez Arribas (2019).

This is a single run (seed 2026), so its numbers differ slightly from the
5-seed means printed by run_extension.py; the report should say which is which.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sigpricing as sp

sp.check_known_indices()
rng = np.random.default_rng(2026)
N_TRAIN = 10_000      # Black-Scholes paths for regression 1 (paper: 10,000)
N_MC = 100_000        # Monte Carlo paths for "market" prices
N_ORACLE = 20_000     # market paths used for the true expected signature

# ---- contracts --------------------------------------------------------------
F_mixed = sp.make_specs(rng)                       # 100 traded: 25 of each type
F_vanilla = sp.make_specs(rng, vanilla_only=True)  # 100 traded vanillas
G_test = sp.make_specs(rng)                        # 100 new exotics to price
all_specs = F_mixed + F_vanilla + G_test
iF = slice(0, 100); iV = slice(100, 200); iG = slice(200, 300)
# positions (within G_test) of the test options that are not Europeans
jG_exo = np.array([i for i, s in enumerate(G_test) if sp.spec_family(s) != "european"])

# ---- regression 1: recipes from Black-Scholes paths ------------------------
X_bs = sp.sim_black_scholes(N_TRAIN, rng)
S_bs = sp.signatures(X_bs)
W = sp.fit_recipes(S_bs, sp.payoffs(X_bs, all_specs))       # (300, 364)

# out-of-sample quality of the recipes on fresh Black-Scholes paths
X_chk = sp.sim_black_scholes(5000, rng)
Y_chk = sp.payoffs(X_chk, all_specs)
Y_hat = sp.signatures(X_chk) @ W.T
fam = [s[0] if s[0] in ("uo", "ui", "var") else "european" for s in all_specs]
recipe_r2 = {}
for f in ["european", "uo", "ui", "var"]:
    idx = [i for i, x in enumerate(fam) if x == f]
    r = [1 - ((Y_hat[:, i] - Y_chk[:, i]) ** 2).sum() / ((Y_chk[:, i] - Y_chk[:, i].mean()) ** 2).sum()
         for i in idx]
    recipe_r2[f] = float(np.median(r))
print("Recipe fit, median out-of-sample R2 by family:", recipe_r2)

# ---- per model: market prices, calibration, prediction ---------------------
subset_rng = np.random.default_rng(7)
sub33 = np.sort(subset_rng.choice(100, 33, replace=False))
sub66 = np.sort(subset_rng.choice(100, 66, replace=False))

results = {"recipe_r2": recipe_r2, "models": {}}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (name, model) in zip(axes, sp.MODELS.items()):
    P = sp.mc_prices(model, all_specs, N_MC, rng)
    P_F, P_V, P_G = P[iF], P[iV], P[iG]
    L_F, L_V, L_G = W[iF], W[iV], W[iG]

    # oracle: true expected signature of the hidden model (not available in
    # practice) -> isolates the error coming from the recipes alone
    E_true = sp.signatures(model(N_ORACLE, rng)).mean(axis=0)

    runs = {
        "Vanillas only (m=100)": sp.calibrate(L_V, P_V),
        "Mixed (m=33)": sp.calibrate(L_F[sub33], P_F[sub33]),
        "Mixed (m=66)": sp.calibrate(L_F[sub66], P_F[sub66]),
        "Mixed (m=100)": sp.calibrate(L_F, P_F),
        "Oracle E (true)": E_true,
    }
    res = {k: sp.metrics(L_G @ E, P_G) for k, E in runs.items()}
    # G_test contains 25 Europeans, which vanilla calibration prices easily;
    # also report the vanilla-only case on the 75 non-European test options
    res["Vanillas only (m=100), non-European test"] = sp.metrics(
        L_G[jG_exo] @ runs["Vanillas only (m=100)"], P_G[jG_exo])
    results["models"][name] = res
    print(f"\n{name}")
    for k, v in res.items():
        print(f"  {k:42s} R2={v['R2']: .6f}  MSE={v['MSE']:.2e}  MAE={v['MAE']:.2e}")

    pred = L_G @ runs["Mixed (m=100)"]
    ax.scatter(pred, P_G, s=10)
    lo, hi = min(pred.min(), P_G.min()), max(pred.max(), P_G.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_title(f"{name}: $R^2$ = {res['Mixed (m=100)']['R2']:.4f}")
    ax.set_xlabel("Predicted price"); ax.set_ylabel("Model (true) price")

fig.tight_layout()
fig.savefig("replication_fig2.png", dpi=150)
with open("replication_results.json", "w") as f:
    json.dump(results, f, indent=2)
