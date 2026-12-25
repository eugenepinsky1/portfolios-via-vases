"""Who cancels, cancelled share of optimized portfolios, and robustness of the krater test. Usage: python code/s05_who_cancels.py [--data data/etf_data]"""
import numpy as np, pandas as pd
from paths import PRICES
import s04_empirical as e

R = pd.read_csv(PRICES, index_col=0, parse_dates=True).pct_change().dropna(); X = R[e.S]
Y = X[e.START:e.END]; y = Y.values; p = y.mean(1); sg = np.sign(p)[:, None]
opp = np.abs(y) * (np.sign(y) == -sg)
# sum_i w|r_i| - |r_p| = 2 sum_i w|r_i| 1{r_i opposite to r_p}
assert np.isclose(2 * opp.mean(1).sum(), np.abs(y).mean(1).sum() - np.abs(p).sum())
prev = R.SPY.rolling(21).std().shift(1).reindex(Y.index).values; hi = prev > np.nanquantile(prev, .9); lo = prev <= np.nanquantile(prev, .9)
print("fund: share of the cancelled volume %, days against portfolio %, own gross moves against portfolio % (all, calm 90, turbulent 10)")
for j, c in enumerate(e.S):
    f = lambda m: 100 * opp[m, j].sum() / np.abs(y[m, j]).sum()
    print(c, round(100 * opp[:, j].sum() / opp.sum(), 1), round(100 * (np.sign(y[:, j]) == -sg[:, 0]).mean(), 1), round(f(np.ones(len(y), bool)), 1), round(f(lo), 1), round(f(hi), 1))
rng = np.random.default_rng(3)


def weights(name, A, cap, ref="ew"):
    e.CAP = cap; e.bnd[:] = [(0, cap)] * 9
    if name == "mad": return e.min_mad(A)
    b = A.mean(1) if ref == "ew" else A @ e.min_var(A)
    return e.target(A, e.bent(b, .5, True))


D = [i for i in pd.Series(np.arange(len(X)), index=X.index).groupby(X.index.to_period("M")).first() if i >= 252]
def bt(name, cap=.25, ref="ew"):
    W = np.array([weights(name, X.values[i - 252:i], cap, ref) for i in D]); return e.run(X, D, W, 1)[0], W
def cmp(a, b, nm):
    ib = e.boot_index(len(a), np.random.default_rng(0)); sa, sb = e.stats(a[None])[0], e.stats(b[None])[0]
    d = np.vstack([e.stats(a[i]) - e.stats(b[i]) for i in np.array_split(ib, 20)]); q = np.percentile(d, [2.5, 97.5], 0)
    print(nm, "skew %+.3f [%+.3f,%+.3f]" % (sa[0] - sb[0], q[0, 0], q[1, 0]), "l5/MAD %+.3f [%+.3f,%+.3f]" % (sa[2] - sb[2], q[0, 2], q[1, 2]), "growth %+.2f [%+.2f,%+.2f]" % (sa[3] - sb[3], q[0, 3], q[1, 3]))
m, Wm = bt("mad"); k, Wk = bt("k"); idx = X.index[D[0]:][:len(m)]
cmp(k, m, "base")
half = idx < "2013-01-01"; cmp(k[half], m[half], "2000-2012"); cmp(k[~half], m[~half], "2013-2025")
m4, _ = bt("mad", .4); k4, _ = bt("k", .4); cmp(k4, m4, "cap 40%"); m1, _ = bt("mad", 1.); k1, _ = bt("k", 1.); cmp(k1, m1, "no cap")
kv, _ = bt("k", .25, "mv"); cmp(kv, m, "reference min variance")
# drift against constant weights, and cancelled share out of sample
def const(W):
    o = []
    for a, i in enumerate(D):
        en = D[a + 1] if a + 1 < len(D) else len(X); o.append(X.values[i:en] @ W[a])
    return pd.Series(np.concatenate(o), index=X.index[D[0]:])[:e.END].values
def share(W):
    g = r = 0
    for a, i in enumerate(D):
        en = min(D[a + 1] if a + 1 < len(D) else len(X), X.index.searchsorted(pd.Timestamp(e.END), "right"))
        if en > i: z = X.values[i:en]; g += (np.abs(z) @ W[a]).sum(); r += np.abs(z @ W[a]).sum()
    return 100 * (1 - r / g)
E = np.full((len(D), 9), 1 / 9); V = np.array([(setattr(e, "CAP", .25), e.bnd.__setitem__(slice(None), [(0, .25)] * 9), e.min_var(X.values[i - 252:i]))[2] for i in D])
for nm, W in (("equal", E), ("min variance", V), ("min MAD", Wm), ("krater .5", Wk)):
    c = const(W); d = e.run(X, D, W, 1)[0]; a = e.run(X, D, W, 12)[0]
    print(nm, "cancelled share OOS %.1f" % share(W), "vol drift/const %.3f %.3f" % (d.std() * 252**.5 * 100, c.std() * 252**.5 * 100), "log growth drift/const %.2f %.2f" % (np.log1p(d).mean() * 25200, np.log1p(c).mean() * 25200))
