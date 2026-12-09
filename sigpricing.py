"""
Replication of Lyons, Nejad & Perez Arribas (2019),
"Numerical method for model-free pricing of exotic derivatives in discrete
time using rough path signatures", Applied Mathematical Finance 26(6).

Pipeline
--------
1. Regression 1 (payoff recipes): simulate Black-Scholes paths, compute
   lead-lag signatures, regress each payoff on the signature -> weights l_G.
2. Hidden "market": simulate a stochastic-volatility model and compute
   Monte Carlo prices of the traded options F and of the test options.
3. Regression 2 (calibration): solve L_F E ~= P_F for the implied expected
   signature E.
4. Price test options as l_G . E and compare with the true model prices.

Signatures are computed with the public `iisignature` library
(https://github.com/bottler/iisignature).
"""
import math
import numpy as np
import iisignature

N_STEPS = 252          # trading days in one year
T = 1.0
DT = T / N_STEPS
LEVEL = 5              # signature truncation level N


# ---------------------------------------------------------------------------
# Paths and signatures
# ---------------------------------------------------------------------------
def lead_lag(X):
    """Lead-lag transform of price paths X (n_paths, n_steps+1) -> (n, 2m-1, 3).

    Coordinates: 0 = time, 1 = lag price, 2 = lead price (paper's Def. 3.1).
    """
    n, m = X.shape
    t = np.linspace(0.0, T, m)
    P = np.empty((n, 2 * m - 1, 3))
    P[:, 0::2, 0] = t
    P[:, 0::2, 1] = X
    P[:, 0::2, 2] = X
    P[:, 1::2, 0] = t[:-1]
    P[:, 1::2, 1] = X[:, :-1]
    P[:, 1::2, 2] = X[:, 1:]
    return P


def signatures(X, level=LEVEL, batch=2000):
    """Truncated signatures of lead-lag paths, with the level-0 term 1 prepended."""
    out = []
    for i in range(0, len(X), batch):
        s = iisignature.sig(lead_lag(X[i:i + batch]), level)
        out.append(np.hstack([np.ones((len(s), 1)), s]))
    return np.vstack(out)


def sig_dim(level=LEVEL, d=3):
    return (d ** (level + 1) - 1) // (d - 1)   # = 364 for d=3, N=5


# ---------------------------------------------------------------------------
# Coordinates of the expected signature that are known exactly
# ---------------------------------------------------------------------------
# iisignature orders each level lexicographically, so the time-only word
# (1,1,...,1) is the first entry of every level. With the level-0 term
# prepended, level n starts at index (3^n - 1)/2 = 0, 1, 4, 13, 40, 121.
#   level 0:                          E = 1
#   time-only word of length n:       E = T^n / n!    (time is deterministic)
#   level-1 price words (2) and (3):  E = E[X_T - X_0] = 0   (martingale)
LEVEL_START = [(3 ** n - 1) // 2 for n in range(LEVEL + 1)]
KNOWN = np.array(LEVEL_START + [2, 3])
E_KNOWN = np.array([T ** n / math.factorial(n) for n in range(LEVEL + 1)] + [0.0, 0.0])


def check_known_indices():
    """Check that KNOWN really points at the coordinates described above.

    A constant price path only moves in time, so its signature must equal
    T^n/n! at the time-only words and 0 everywhere else. For any path, the
    level-1 lag and lead coordinates must both equal X_T - X_0."""
    s = signatures(np.ones((1, N_STEPS + 1)))[0]
    assert np.allclose(s[LEVEL_START], E_KNOWN[:LEVEL + 1]), "time-only words misplaced"
    rest = np.delete(s, LEVEL_START)
    assert np.allclose(rest, 0.0), "constant path has non-zero price terms"
    X = sim_black_scholes(1, np.random.default_rng(0))
    s = signatures(X)[0]
    assert np.allclose(s[[2, 3]], X[0, -1] - X[0, 0]), "level-1 price words misplaced"


# ---------------------------------------------------------------------------
# Path simulators (all martingales started at X_0 = 1, zero rates)
# ---------------------------------------------------------------------------
def _from_vol(sig, Z):
    """Build log-Euler paths from per-step volatilities sig and normals Z."""
    incr = sig * np.sqrt(DT) * Z - 0.5 * sig ** 2 * DT
    logX = np.hstack([np.zeros((len(Z), 1)), np.cumsum(incr, axis=1)])
    return np.exp(logX)


def sim_black_scholes(n, rng, vol_range=(0.05, 0.40)):
    """Training paths for regression 1: constant vol drawn per path (paper 5.1)."""
    vol = rng.uniform(*vol_range, size=(n, 1))
    Z = rng.standard_normal((n, N_STEPS))
    return _from_vol(np.broadcast_to(vol, Z.shape), Z)


def sim_hull_white(n, rng, v0=0.04, xi=0.8, rho=0.0):
    """Hull-White (1987): variance follows a driftless geometric Brownian motion."""
    Z1 = rng.standard_normal((n, N_STEPS))
    Z2 = rho * Z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal((n, N_STEPS))
    logV = np.log(v0) + np.hstack([np.zeros((n, 1)),
                                   np.cumsum(xi * np.sqrt(DT) * Z2 - 0.5 * xi ** 2 * DT, axis=1)])[:, :-1]
    return _from_vol(np.sqrt(np.exp(logV)), Z1)


def sim_garch(n, rng, long_var=0.04, alpha=0.08, beta=0.90):
    """GARCH(1,1) on daily log-returns, annualised long-run variance long_var."""
    omega = (1 - alpha - beta) * long_var * DT
    Z = rng.standard_normal((n, N_STEPS))
    s2 = np.full(n, long_var * DT)
    sig = np.empty((n, N_STEPS))
    for k in range(N_STEPS):
        sig[:, k] = np.sqrt(s2 / DT)
        r = np.sqrt(s2) * Z[:, k]
        s2 = omega + alpha * r ** 2 + beta * s2
    return _from_vol(sig, Z)


def sim_rough_vol(n, rng, xi0=0.04, eta=1.5, H=0.1):
    """Simplified rough Bergomi: V_t = xi0 exp(eta W^H_t - eta^2 t^{2H} / 2),
    W^H a fractional Brownian motion (Cholesky), independent of the price noise."""
    t = np.arange(1, N_STEPS + 1) * DT
    s, u = np.meshgrid(t, t)
    cov = 0.5 * (s ** (2 * H) + u ** (2 * H) - np.abs(s - u) ** (2 * H))
    Lc = np.linalg.cholesky(cov + 1e-12 * np.eye(N_STEPS))
    WH = rng.standard_normal((n, N_STEPS)) @ Lc.T
    WH = np.hstack([np.zeros((n, 1)), WH])[:, :-1]
    tt = np.concatenate([[0.0], t[:-1]])
    V = xi0 * np.exp(eta * WH - 0.5 * eta ** 2 * tt ** (2 * H))
    return _from_vol(np.sqrt(V), rng.standard_normal((n, N_STEPS)))


MODELS = {"Hull-White": sim_hull_white, "GARCH": sim_garch, "Rough vol": sim_rough_vol}


# ---------------------------------------------------------------------------
# Payoffs (maturity 1 year, X_0 = 1)
# ---------------------------------------------------------------------------
def make_specs(rng, n_each=25, vanilla_only=False):
    """Random contracts: Europeans, up-and-out, up-and-in, variance options."""
    specs = []
    if vanilla_only:
        for _ in range(4 * n_each):
            specs.append((rng.choice(["call", "put"]), rng.uniform(0.8, 1.2)))
        return specs
    for _ in range(n_each):
        specs.append((rng.choice(["call", "put"]), rng.uniform(0.8, 1.2)))
    for _ in range(n_each):
        specs.append(("uo", rng.uniform(0.8, 1.1), rng.uniform(1.1, 1.4)))
    for _ in range(n_each):
        specs.append(("ui", rng.uniform(0.8, 1.1), rng.uniform(1.1, 1.4)))
    for _ in range(n_each):
        specs.append(("var", rng.uniform(0.01, 0.08)))
    return specs


def payoffs(X, specs):
    """Cash flows of each contract on each path -> (n_paths, n_specs)."""
    XT = X[:, -1]
    M = X.max(axis=1)
    QV = (np.diff(X, axis=1) ** 2).sum(axis=1)       # quadratic variation
    cols = []
    for s in specs:
        kind = s[0]
        if kind == "call":
            cols.append(np.maximum(XT - s[1], 0))
        elif kind == "put":
            cols.append(np.maximum(s[1] - XT, 0))
        elif kind == "uo":
            cols.append(np.maximum(XT - s[1], 0) * (M < s[2]))
        elif kind == "ui":
            cols.append(np.maximum(XT - s[1], 0) * (M >= s[2]))
        elif kind == "var":
            cols.append(np.maximum(QV - s[1], 0))
        elif kind == "asian":                         # arithmetic-average call
            cols.append(np.maximum(X[:, 1:].mean(axis=1) - s[1], 0))
        elif kind == "lookback":                      # fixed-strike lookback call
            cols.append(np.maximum(M - s[1], 0))
    return np.column_stack(cols)


def make_out_of_family_specs(rng, n_each=25):
    """Contract types NOT among the traded family F (extension 3)."""
    specs = [("asian", rng.uniform(0.85, 1.15)) for _ in range(n_each)]
    specs += [("lookback", rng.uniform(1.0, 1.3)) for _ in range(n_each)]
    return specs


def spec_family(spec):
    """Payoff family of a contract: 'european', 'uo', 'ui', 'var', 'asian' or 'lookback'."""
    return "european" if spec[0] in ("call", "put") else spec[0]


def mc_prices(model, specs, n, rng, chunk=20000):
    """True prices under a hidden model, by Monte Carlo."""
    tot = np.zeros(len(specs))
    done = 0
    while done < n:
        k = min(chunk, n - done)
        tot += payoffs(model(k, rng), specs).sum(axis=0)
        done += k
    return tot / n


# ---------------------------------------------------------------------------
# The two regressions
# ---------------------------------------------------------------------------
def fit_recipes(S, Y):
    """Regression 1: least-squares weights l with Y ~= S l (one column per payoff)."""
    W, *_ = np.linalg.lstsq(S, Y, rcond=None)
    return W.T                                       # (n_payoffs, sig_dim)


def calibrate(L_F, P_F, method="lstsq", lam=0.0):
    """Regression 2: implied expected signature E with L_F E ~= P_F.

    method="lstsq": minimum-norm least squares (what generic solvers return).
    method="ridge": Tikhonov / ridge with penalty lam (for the extension).
    """
    if method == "lstsq":
        E, *_ = np.linalg.lstsq(L_F, P_F, rcond=None)
        return E
    if method == "ridge":
        A = L_F.T @ L_F + lam * np.eye(L_F.shape[1])
        return np.linalg.solve(A, L_F.T @ P_F)
    raise ValueError(method)


def ridge_to_prior(L_F, P_F, E0, lam):
    """Ridge shrinking E towards a reference expected signature E0:
    argmin ||L_F E - P_F||^2 + lam ||E - E0||^2."""
    r = P_F - L_F @ E0
    if lam == 0:
        d, *_ = np.linalg.lstsq(L_F, r, rcond=None)
    else:
        d = np.linalg.solve(L_F.T @ L_F + lam * np.eye(L_F.shape[1]), L_F.T @ r)
    return E0 + d


def ridge_cv(L_F, P_F, E0=None, lams=np.logspace(-14, 0, 29), k=5, seed=0):
    """Choose lam by k-fold cross-validation over the traded options, then refit.
    E0=None shrinks towards 0 (plain ridge); otherwise towards the prior E0."""
    E0 = np.zeros(L_F.shape[1]) if E0 is None else E0
    folds = np.array_split(np.random.default_rng(seed).permutation(len(P_F)), k)
    cv = []
    for lam in lams:
        err = 0.0
        for f in folds:
            tr = np.setdiff1d(np.arange(len(P_F)), f)
            E = ridge_to_prior(L_F[tr], P_F[tr], E0, lam)
            err += ((L_F[f] @ E - P_F[f]) ** 2).sum()
        cv.append(err)
    best = lams[int(np.argmin(cv))]
    return ridge_to_prior(L_F, P_F, E0, best), best


# ---------------------------------------------------------------------------
# Corrected ridge: known coordinates fixed, remaining columns standardised
# ---------------------------------------------------------------------------
# The ridge above penalises every coordinate of E equally. That shrinks the
# coordinates we know exactly (level 0 = 1, time-only words = T^n/n!, level-1
# price words = 0) towards 0 or towards the prior, and, because the columns
# of L_F differ by orders of magnitude across signature levels, one lam
# penalises some levels far more than others. The functions below fix the
# known coordinates and standardise the columns of the free ones.
LAMS_STD = np.logspace(-10, 2, 25)


def _ridge_path(A, r, lams):
    """argmin_d ||A d - r||^2 + lam ||d||^2 for every lam, from a single SVD.
    lam = 0 gives the minimum-norm least-squares solution."""
    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    tol = sv.max() * max(A.shape) * np.finfo(float).eps if sv.size else 0.0
    Ur = U.T @ r
    out = []
    for lam in lams:
        f = np.where(sv > tol, sv / (sv ** 2 + lam), 0.0)
        out.append(Vt.T @ (f * Ur))
    return out


def ridge_fixed_path(L_F, P_F, E0, lams):
    """Ridge towards E0 with the KNOWN coordinates fixed at E_KNOWN and the
    free columns of L_F standardised to unit norm. One E per lam."""
    free = np.setdiff1d(np.arange(L_F.shape[1]), KNOWN)
    base = np.array(E0, dtype=float)
    base[KNOWN] = E_KNOWN
    r = P_F - L_F @ base
    A = L_F[:, free]
    s = np.linalg.norm(A, axis=0)
    s[s == 0] = 1.0
    Es = []
    for d in _ridge_path(A / s, r, lams):
        E = base.copy()
        E[free] += d / s
        Es.append(E)
    return Es


def ridge_cv_fixed(L_F, P_F, E0=None, lams=LAMS_STD, k=5, seed=0):
    """As ridge_cv, but with known coordinates fixed and standardised columns.
    E0=None shrinks the free coordinates towards 0; otherwise towards E0."""
    E0 = np.zeros(L_F.shape[1]) if E0 is None else E0
    folds = np.array_split(np.random.default_rng(seed).permutation(len(P_F)), k)
    cv = np.zeros(len(lams))
    for f in folds:
        tr = np.setdiff1d(np.arange(len(P_F)), f)
        for j, E in enumerate(ridge_fixed_path(L_F[tr], P_F[tr], E0, lams)):
            cv[j] += ((L_F[f] @ E - P_F[f]) ** 2).sum()
    best = lams[int(np.argmin(cv))]
    return ridge_fixed_path(L_F, P_F, E0, [best])[0], best


def metrics(pred, true):
    err = pred - true
    r2 = 1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum()
    return {"R2": r2, "MSE": (err ** 2).mean(), "MAE": np.abs(err).mean()}
