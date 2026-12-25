"""Is it the rebalancing schedule or the estimation window?

Design of Shah et al. (2026): maximize the mean daily return of the window subject to a budget on one risk proxy
(volatility, MAD, IQR, central 95% range), long-only, at most 25% per fund, the rest in cash at zero return,
weights held constant within a period. In that design the window is as long as the holding period.
Here every window length is crossed with every schedule. Usage: python code/s08_window_test.py [--data data/etf_data] [--out output]
"""
import os, pickle, itertools
from paths import PRICES, OUT as out
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import linprog, minimize

S = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]; n = 9; CAP = .25
WIN = [21, 63, 126, 252]; STEP = {"Monthly": 1, "Quarterly": 3, "Semi-annual": 6, "Annual": 12}
PROXY = ["Volatility", "MAD", "IQR", "P95"]; BUD = [.05, .10, .15]
SCALE = {"Volatility": 1., "MAD": np.sqrt(2 / np.pi), "IQR": 1.349, "P95": 3.92}
RISK = {"Volatility": lambda p: p.std(ddof=1), "MAD": lambda p: np.abs(p - p.mean()).mean(),
        "IQR": lambda p: np.subtract(*np.percentile(p, [75, 25])), "P95": lambda p: np.subtract(*np.percentile(p, [97.5, 2.5]))}

X = pd.read_csv(PRICES, index_col=0, parse_dates=True).pct_change().dropna()[S]["1999-01-04":"2025-12-30"]
A = X.values * 100
MON = [i for i in pd.Series(np.arange(len(X)), index=X.index).groupby(X.index.to_period("M")).first() if i >= 252]


def lp_mad(B, b):
    T = len(B); D = B - B.mean(0); I = np.eye(T)
    M = np.vstack([np.hstack([D, -I]), np.hstack([-D, -I]), np.r_[np.zeros(n), np.ones(T) / T][None], np.r_[np.ones(n), np.zeros(T)][None]])
    s = linprog(np.r_[-B.mean(0), np.zeros(T)], M, np.r_[np.zeros(2 * T), b, 1], bounds=[(0, CAP)] * n + [(0, None)] * T, method="highs")
    return np.clip(s.x[:n], 0, CAP)


def solve(B, proxy, b):
    mu = B.mean(0)
    if mu.max() <= 0: return np.zeros(n)
    if proxy == "MAD": return lp_mad(B, b)
    f = RISK[proxy]; best, val = np.zeros(n), 0.
    # returning weight to cash scales every proxy down in proportion, so any direction can be made feasible
    starts = [np.full(n, 1 / n)] if proxy == "Volatility" else [np.full(n, 1 / n), lp_mad(B, b * SCALE["MAD"] / SCALE[proxy])]
    C = np.cov(B.T); con = {"type": "ineq", "fun": (lambda w: b * b - w @ C @ w)} if proxy == "Volatility" else {"type": "ineq", "fun": lambda w: b - f(B @ w)}
    if proxy == "Volatility": con["jac"] = lambda w: -2 * C @ w
    for w0 in starts:
        cand = [w0, minimize(lambda w: -mu @ w, w0, jac=lambda w: -mu, bounds=[(0, CAP)] * n, method="SLSQP",
                             constraints=[con, {"type": "ineq", "fun": lambda w: 1 - w.sum(), "jac": lambda w: -np.ones(n)}], options={"maxiter": 200, "ftol": 1e-10}).x]
        for w in cand:
            w = np.clip(w, 0, CAP); w = w / max(1, w.sum()); r = f(B @ w)
            if r > b: w = w * b / r
            if mu @ w > val: best, val = w, mu @ w
    return best


def job(k):
    i, L = k; B = A[i - L:i]
    return k, {(p, q): solve(B, p, q / 252**.5 * 100 * SCALE[p]) for p in PROXY for q in BUD}


def path(W, step, off):
    """daily returns with constant weights; first solve at the first month, then every `step` months from `off`"""
    out = []; use = [0] + [m for m in range(1, len(MON)) if (m - off) % step == 0]
    for a, m in enumerate(use):
        e = MON[use[a + 1]] if a + 1 < len(use) else len(X); out.append(A[MON[m]:e] @ W[m] / 100)
    return np.concatenate(out)


if __name__ == "__main__":
    with Pool(os.cpu_count()) as p: W = dict(p.imap_unordered(job, [(i, L) for i in MON for L in WIN], chunksize=8))
    pickle.dump((MON, W), open(out / "window_weights.pkl", "wb"))
    ser = {}
    for L, (f, st), p, q in itertools.product(WIN, STEP.items(), PROXY, BUD):
        w = [W[i, L][p, q] for i in MON]; ser[L, f, p, q] = np.array([path(w, st, o) for o in range(st)])
    rows = []
    for (L, f, p, q), x in ser.items():
        lg = np.log1p(x); N = x.shape[1]; g = lambda v: (np.exp(v.mean(-1) * 252) - 1) * 100
        rows.append(dict(window=L, schedule=f, proxy=p, budget=q, growth_jan=g(lg[0]), growth=g(lg).mean(), vol=(x.std(1) * 252**.5 * 100).mean(), growth_min=g(lg).min(), growth_max=g(lg).max()))
    t = pd.DataFrame(rows); t["ratio"] = t.growth / t.vol; t.to_csv(out / "window_test.csv", index=False)
    pickle.dump({k: np.log1p(x).mean(0) for k, x in ser.items()}, open(out / "window_series.pkl", "wb"))
    F = list(STEP)
    for v in ("growth_jan", "growth", "vol", "ratio"):
        print("\n" + v + ", mean over 4 proxies and 3 budgets\n", t.pivot_table(index="window", columns="schedule", values=v)[F].round(3))
    print("\ncoupled design, January start, growth\n", t[t.apply(lambda r: dict(zip(F, WIN))[r.schedule] == r.window, axis=1)].pivot_table(index=["proxy", "budget"], columns="schedule", values="growth_jan")[F].round(2))
    # two-way effects and proxy effect
    for v in ("growth", "vol", "ratio"):
        z = t.pivot_table(index=["proxy", "budget"], columns=["window", "schedule"], values=v)
        cube = np.array([[z[L][f].values for f in F] for L in WIN]); px = t.pivot_table(index=["window", "schedule", "budget"], columns="proxy", values=v).values
        diag = np.array([cube[j, j] for j in range(4)])
        print(v, "mean range: across windows (schedule fixed)", np.ptp(cube, 0).mean().round(3), "| across schedules (window fixed)", np.ptp(cube, 1).mean().round(3),
              "| coupled diagonal", np.ptp(diag, 0).mean().round(3), "| across proxies", np.ptp(px, 1).mean().round(3))
    # bootstrap of log growth averaged over proxies and budgets (and over starting months)
    m = {(L, f): np.mean([np.log1p(ser[L, f, p, q]).mean(0) for p in PROXY for q in BUD], 0) for L in WIN for f in F}
    N = len(m[21, "Monthly"]); rng = np.random.default_rng(0); ib = (rng.integers(0, N, (2000, N // 21 + 1))[:, :, None] + np.arange(21)).reshape(2000, -1)[:, :N] % N
    def ci(a, b, name):
        d = (m[a] - m[b]) * 25200; print(f"{name}: {d.mean():+.2f} [{np.percentile(d[ib].mean(1), 2.5):+.2f}, {np.percentile(d[ib].mean(1), 97.5):+.2f}]")
    ci((126, "Semi-annual"), (21, "Monthly"), "coupled: semi-annual/126 minus monthly/21")
    ci((252, "Annual"), (21, "Monthly"), "coupled: annual/252 minus monthly/21")
    for L in WIN: ci((L, "Semi-annual"), (L, "Monthly"), f"window {L}: semi-annual minus monthly")
    for f in F: ci((126, f), (21, f), f"{f}: window 126 minus 21"); ci((252, f), (21, f), f"{f}: window 252 minus 21")
