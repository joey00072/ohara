"""Scaling-law math for the v2 study (numpy only; see docs/scaling/method.md).

Every function here is pure: arrays in, numbers out. ``fit.py`` does the I/O, grouping,
bootstrap bookkeeping and reporting.

Conventions: N = active non-embedding parameters, D = training tokens, F(N) = forward
non-embedding FLOPs per token (attention at the training context), C = 3 F D.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

# ----------------------------------------------------------------------------- optimizers


def nelder_mead(f: Callable[[np.ndarray], float], x0: Sequence[float], step: Sequence[float],
                iters: int = 4000, tol: float = 1e-12) -> tuple[np.ndarray, float]:
    """Plain Nelder-Mead (no scipy in the env). Returns (x, f(x))."""
    n = len(x0)
    simplex = [np.asarray(x0, float)]
    for i in range(n):
        x = np.asarray(x0, float).copy()
        x[i] += step[i]
        simplex.append(x)
    values = [f(x) for x in simplex]
    for _ in range(iters):
        order = np.argsort(values)
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        if abs(values[-1] - values[0]) <= tol * (1 + abs(values[0])):
            break
        centroid = np.mean(simplex[:-1], axis=0)
        reflected = centroid + (centroid - simplex[-1])
        fr = f(reflected)
        if fr < values[0]:
            expanded = centroid + 2 * (centroid - simplex[-1])
            fe = f(expanded)
            simplex[-1], values[-1] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = reflected, fr
        else:
            contracted = centroid + 0.5 * (simplex[-1] - centroid)
            fc = f(contracted)
            if fc < values[-1]:
                simplex[-1], values[-1] = contracted, fc
            else:
                simplex = [simplex[0] + 0.5 * (x - simplex[0]) for x in simplex]
                values = [f(x) for x in simplex]
    i = int(np.argmin(values))
    return simplex[i], float(values[i])


def huber_weights(residuals: np.ndarray, delta: float | None) -> np.ndarray:
    if delta is None:
        return np.ones_like(residuals)
    a = np.abs(residuals)
    return np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-300))


# ----------------------------------------------------------------------------- LR


def quadratic_vertex(x: Sequence[float], y: Sequence[float]) -> dict | None:
    """Least-squares y = k (x - x0)^2 + y0 over all points. None if fewer than 3 points or k <= 0.

    ``bracketed`` is True when x0 lies strictly inside the sampled range and the best sample is
    not at an edge (Chinchilla/Marin bracketing rule: never trust an extrapolated vertex)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or len(np.unique(x)) < 3:
        return None
    c2, c1, c0 = np.polyfit(x, y, 2)
    if c2 <= 0:
        return None
    x0 = -c1 / (2 * c2)
    x_best = x[int(np.argmin(y))]
    bracketed = bool(x.min() < x0 < x.max() and x.min() < x_best < x.max())
    return {"x0": float(x0), "y0": float(c0 - c1 * c1 / (4 * c2)), "k": float(c2), "bracketed": bracketed}


def lr_vertex(lrs: Sequence[float], losses: Sequence[float], noise: float = 0.0,
              rng: np.random.Generator | None = None, draws: int = 300) -> dict | None:
    """Optimal LR of one (config, width, batch, D) curve: quadratic in ln lr.

    Uses the best point and its two neighbours on each side (up to 5 points), so far-off LRs
    (where the loss is not quadratic) do not bend the vertex. Error bars: refit with Gaussian
    noise of ``noise`` on every point (16-84%)."""
    order = np.argsort(lrs)
    x = np.log(np.asarray(lrs, float)[order])
    y = np.asarray(losses, float)[order]
    i = int(np.argmin(y))
    lo, hi = max(0, i - 2), min(len(x), i + 3)
    if hi - lo < 3:
        lo, hi = max(0, min(lo, len(x) - 3)), max(hi, min(len(x), 3))
    v = quadratic_vertex(x[lo:hi], y[lo:hi])
    if v is None:
        return {"lr": float(math.exp(x[i])), "loss": float(y[i]), "bracketed": False,
                "lr_lo": math.nan, "lr_hi": math.nan, "curvature": math.nan}
    edge = i in (0, len(x) - 1)
    out = {"lr": math.exp(v["x0"]), "loss": v["y0"], "bracketed": v["bracketed"] and not edge,
           "curvature": v["k"], "lr_lo": math.nan, "lr_hi": math.nan}
    if noise > 0 and rng is not None:
        xs = []
        for _ in range(draws):
            w = quadratic_vertex(x[lo:hi], y[lo:hi] + rng.normal(0, noise, hi - lo))
            if w is not None:
                xs.append(w["x0"])
        if xs:
            out["lr_lo"], out["lr_hi"] = (float(math.exp(q)) for q in np.quantile(xs, [0.16, 0.84]))
    return out


def pooled_lr_law(groups: Sequence, lr: Sequence[float], loss: Sequence[float],
                  covariates: dict[str, Sequence[float]], refs: dict[str, float] | None = None,
                  max_dist: float = 1.2) -> dict:
    """One LR law over many curves (W7's pooled fit, generalised):

        loss = off[group] + k (ln lr - ln lr*)^2,  ln lr* = c + sum_j e_j ln(x_j / ref_j)

    with one offset per curve (group), shared curvature k, and covariates x_j (e.g. width,
    tokens, batch). Offsets and k are solved in closed form; (c, e) by Nelder-Mead. Points
    more than ``max_dist`` (in ln lr) from their curve's best point are dropped: the loss is
    only quadratic near the optimum. Returns c, exponents, k, rmse, offsets per group."""
    lr, y = np.asarray(lr, float), np.asarray(loss, float)
    gid = {}
    g = np.array([gid.setdefault(k, len(gid)) for k in groups])
    keep = np.ones(len(y), bool)
    for j in range(len(gid)):
        m = g == j
        best = np.log(lr[m][np.argmin(y[m])])
        keep[m] = np.abs(np.log(lr[m]) - best) <= max_dist
    lr, y, g = lr[keep], y[keep], g[keep]
    names = list(covariates)
    refs = refs or {}
    z = np.stack([np.log(np.asarray(covariates[n], float)[keep] / refs.get(n, 1.0)) for n in names], 1) \
        if names else np.zeros((len(y), 0))
    x = np.log(lr)
    onehot = np.eye(len(gid))[g]
    counts = onehot.sum(0)

    def centered(v):
        return v - (v @ onehot / counts) @ onehot.T

    yc = centered(y)

    def solve(theta):
        mu = theta[0] + z @ theta[1:]
        q = (x - mu) ** 2
        qc = centered(q)
        k = max(float(qc @ yc / max(qc @ qc, 1e-300)), 0.0)
        return k, float(((yc - k * qc) ** 2).sum()), q

    start = np.array([float(np.mean(x))] + [0.0] * len(names))
    theta, sse = nelder_mead(lambda t: solve(t)[1], start, [0.5] + [0.2] * len(names))
    k, sse, q = solve(theta)
    offsets = (y - k * q) @ onehot / counts
    inverse = {v: kk for kk, v in gid.items()}
    return {"c": float(theta[0]), "exponents": dict(zip(names, map(float, theta[1:]))), "k": k,
            "rmse": math.sqrt(sse / len(y)), "n_points": int(len(y)), "refs": dict(refs),
            "offsets": {inverse[j]: float(offsets[j]) for j in range(len(gid))}}


def lr_law_predict(law: dict, **covariates: float) -> float:
    ln = law["c"] + sum(e * math.log(covariates[n] / law["refs"].get(n, 1.0))
                        for n, e in law["exponents"].items())
    return math.exp(ln)


# ----------------------------------------------------------------------------- L(N, D)

EXPONENT_GRID = np.linspace(0.05, 1.0, 96)


def chinchilla_loss(params: dict, n, d):
    return params["E"] + params["A"] * (np.asarray(n, float) / 1e8) ** -params["alpha"] \
        + params["B"] * (np.asarray(d, float) / 1e9) ** -params["beta"]


def fit_chinchilla(n, d, loss, *, huber_delta: float | None = 1e-3, alphas=EXPONENT_GRID,
                   betas=EXPONENT_GRID, refine: bool = True) -> dict | None:
    """Approach 3: L = E + A (N/1e8)^-alpha + B (D/1e9)^-beta.

    Grid over (alpha, beta) with (E, A, B) by (Huber-IRLS) linear least squares, A, B >= 0,
    then a Nelder-Mead polish of all five in the Huber objective. N and D are normalised so
    A and B are the loss terms at 100M params / 1B tokens. Hoffmann et al. fit a Huber loss on
    log-loss residuals; on bpb in [0.6, 1.2] residuals in loss space are equivalent up to scale."""
    n, d, y = (np.asarray(v, float) for v in (n, d, loss))
    if len(y) < 5:
        return None
    xn, xd = np.log(n / 1e8), np.log(d / 1e9)

    def linear(a, b, iters=4 if huber_delta else 1):
        design = np.stack([np.ones_like(xn), np.exp(-a * xn), np.exp(-b * xd)], 1)
        w = np.ones_like(y)
        coef = None
        for _ in range(iters):
            sw = np.sqrt(w)
            coef, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
            w = huber_weights(y - design @ coef, huber_delta)
        if coef[1] < 0 or coef[2] < 0:
            return None
        r = y - design @ coef
        return objective(r), coef

    def objective(r):
        if huber_delta is None:
            return float((r ** 2).sum())
        a = np.abs(r)
        return float(np.where(a <= huber_delta, 0.5 * r ** 2, huber_delta * (a - 0.5 * huber_delta)).sum())

    best = None
    for a in alphas:
        for b in betas:
            out = linear(a, b)
            if out and (best is None or out[0] < best[0]):
                best = (out[0], a, b, *out[1])
    if best is None:
        return None
    _, a, b, e, ka, kb = best
    if refine:
        def f(t):
            e_, la, al, lb, be = t
            if al <= 0.01 or be <= 0.01 or al > 2 or be > 2:
                return 1e9
            r = y - (e_ + math.exp(la) * np.exp(-al * xn) + math.exp(lb) * np.exp(-be * xd))
            return objective(r)
        t, _ = nelder_mead(f, [e, math.log(max(ka, 1e-9)), a, math.log(max(kb, 1e-9)), b],
                           [0.01, 0.1, 0.02, 0.1, 0.02], iters=3000)
        e, ka, a, kb, b = t[0], math.exp(t[1]), t[2], math.exp(t[3]), t[4]
    params = {"E": float(e), "A": float(ka), "alpha": float(a), "B": float(kb), "beta": float(b)}
    params["rmse"] = float(math.sqrt(np.mean((y - chinchilla_loss(params, n, d)) ** 2)))
    params["n_points"] = int(len(y))
    return params


def flops_model(n: Sequence[float], f: Sequence[float]) -> Callable[[np.ndarray], np.ndarray]:
    """F(N) from the measured shapes: ln F quadratic (or linear with <3 sizes) in ln N.

    For our hybrid F/N is not constant: attention at 4k is 9-34% of forward FLOPs."""
    ln_n, ln_f = np.log(np.asarray(n, float)), np.log(np.asarray(f, float))
    deg = 2 if len(np.unique(ln_n)) >= 4 else 1
    coef = np.polyfit(ln_n, ln_f, deg)
    return lambda x: np.exp(np.polyval(coef, np.log(np.asarray(x, float))))


def compute_optimal(params: dict, budget: float, flops: Callable, n_range=(1e6, 1e12),
                    points: int = 2000) -> dict:
    """argmin_N L(N, C / (3 F(N))) on a log grid."""
    grid = np.exp(np.linspace(*np.log(n_range), points))
    d = budget / (3 * flops(grid))
    losses = chinchilla_loss(params, grid, d)
    i = int(np.argmin(losses))
    return {"N": float(grid[i]), "D": float(d[i]), "L": float(losses[i]),
            "tokens_per_param": float(d[i] / grid[i]), "edge": i in (0, points - 1)}


def chinchilla_closed_form_exponents(params: dict) -> tuple[float, float]:
    """Under C ~ N D: N* ~ C^(beta/(alpha+beta)), D* ~ C^(alpha/(alpha+beta))."""
    s = params["alpha"] + params["beta"]
    return params["beta"] / s, params["alpha"] / s


# ----------------------------------------------------------------------------- isoflop (Approach 2)


def interpolate_loss(d: Sequence[float], loss: Sequence[float], target: float) -> float | None:
    """Loss of one size at ``target`` tokens from its branches: local quadratic in ln D through
    the three nearest branches (linear with two). None outside the sampled range (no extrapolation)."""
    d, loss = np.asarray(d, float), np.asarray(loss, float)
    order = np.argsort(d)
    d, loss = d[order], loss[order]
    if len(d) == 0 or not d[0] * (1 - 1e-9) <= target <= d[-1] * (1 + 1e-9):
        return None
    if len(d) == 1:
        return float(loss[0])
    x, t = np.log(d), math.log(target)
    if len(d) == 2:
        return float(np.interp(t, x, loss))
    j = int(np.clip(np.searchsorted(x, t), 1, len(x) - 1))
    lo = max(0, min(j - 1, len(x) - 3))
    c = np.polyfit(x[lo:lo + 3], loss[lo:lo + 3], 2)
    return float(np.polyval(c, t))


def isoflop_optimum(n: Sequence[float], loss: Sequence[float]) -> dict | None:
    """Parabola in ln N through one budget's points; None unless >= 3 sizes, convex and bracketed."""
    if len(n) < 3:
        return None
    v = quadratic_vertex(np.log(n), loss)
    if v is None or not v["bracketed"]:
        return None
    return {"N": math.exp(v["x0"]), "L": v["y0"], "curvature": v["k"]}


def fit_power_law(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    """y = k x^a by least squares in log space; returns (k, a)."""
    a, b = np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)
    return float(math.exp(b)), float(a)


def fit_saturating(c: Sequence[float], loss: Sequence[float]) -> dict | None:
    """L*(C) = E + K (C/1e18)^-gamma: grid over gamma, linear least squares for E, K >= 0."""
    c, y = np.asarray(c, float), np.asarray(loss, float)
    if len(y) < 3:
        return None
    x = np.log(c / 1e18)
    best = None
    for g in np.linspace(0.01, 1.0, 397):
        design = np.stack([np.ones_like(x), np.exp(-g * x)], 1)
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        if coef[1] <= 0:
            continue
        err = float(((design @ coef - y) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, g, coef[0], coef[1])
    if best is None:
        return None
    return {"gamma": float(best[1]), "E": float(best[2]), "K": float(best[3])}


# ----------------------------------------------------------------------------- batch


def batch_token_cost(batches: Sequence[float], tokens_to_target: Sequence[float]) -> dict | None:
    """McCandlish et al.: D_B = D_min (1 + B / B_noise). Linear in B: D_B = D_min + (D_min/B_noise) B."""
    b, t = np.asarray(batches, float), np.asarray(tokens_to_target, float)
    if len(b) < 2:
        return None
    slope, icept = np.polyfit(b, t, 1)
    if icept <= 0 or slope <= 0:
        return None
    return {"D_min": float(icept), "B_noise": float(icept / slope)}


def tokens_to_reach(d: Sequence[float], loss: Sequence[float], target: float) -> float | None:
    """Tokens at which a (decreasing) loss-vs-D envelope reaches ``target`` (log-linear interp)."""
    d, loss = np.asarray(d, float), np.asarray(loss, float)
    order = np.argsort(d)
    d, loss = d[order], loss[order]
    for i in range(len(d) - 1):
        if loss[i] >= target >= loss[i + 1] and loss[i] > loss[i + 1]:
            f = (loss[i] - target) / (loss[i] - loss[i + 1])
            return float(math.exp(math.log(d[i]) + f * (math.log(d[i + 1]) - math.log(d[i]))))
    return None


# ----------------------------------------------------------------------------- experts


def sparsity_fit(sparsity: Sequence[float], loss: Sequence[float]) -> dict | None:
    """Loss vs ln(E/k) at fixed active size and tokens: quadratic in ln s (linear if 2 points).

    Returns the slope at the geometric-mean sparsity (bpb per doubling of E/k) and, when the
    curve is convex and the vertex is inside the sampled range, the loss-optimal sparsity."""
    s, y = np.asarray(sparsity, float), np.asarray(loss, float)
    if len(np.unique(s)) < 2:
        return None
    x = np.log2(s)
    if len(np.unique(x)) >= 3:
        c2, c1, _ = np.polyfit(x, y, 2)
        xm = float(np.mean(x))
        slope = 2 * c2 * xm + c1
        v = quadratic_vertex(x, y)
        best = 2 ** v["x0"] if v and v["bracketed"] else None
        return {"slope_per_doubling": float(slope), "optimal_sparsity": best, "curvature": float(c2)}
    c1, _ = np.polyfit(x, y, 1)
    return {"slope_per_doubling": float(c1), "optimal_sparsity": None, "curvature": math.nan}


def effective_param_multiplier(params: dict, n_active: float, d: float, loss: float) -> float | None:
    """N_eq / N: active params the baseline family needs at the same D to reach ``loss``.

    Clark et al.'s 'effective parameter count', measured against our own baseline L(N, D)."""
    rest = loss - params["E"] - params["B"] * (d / 1e9) ** -params["beta"]
    if rest <= 0:
        return math.inf
    n_eq = 1e8 * (rest / params["A"]) ** (-1 / params["alpha"])
    return float(n_eq / n_active)
