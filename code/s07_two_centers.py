"""MAD about the mean and about the median: checks, sector table, portfolios and figure.
Usage: python code/s07_two_centers.py [--data data/etf_data] [--out output]"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from paths import PRICES, OUT, FIGURES as out
import s04_empirical as e
CLAY, BLUE, GREY = "#B5562B", "#2F5D8A", "#6B6B6B"
H = lambda x: np.abs(x - np.median(x)).mean()


def mean_family(x):
    """split at the mean: difference of the heights, and share of MAD left when each part is replaced by its own cylinder"""
    m = x.mean(); a, b = x[x > m], x[x <= m]; T = len(x)
    assert np.isclose((a - m).sum(), (m - b).sum())  # equal silhouettes
    return (len(b) - len(a)) / T, (np.abs(a - a.mean()).sum() + np.abs(b - b.mean()).sum()) / T / e.mad(x)


def min_h(A, cap=.25):
    """minimum MAD about the median: weights w and a free center m"""
    T, n = A.shape; I = np.eye(T); o = np.ones((T, 1)); Z = np.zeros((T, 0))
    s = linprog(np.r_[np.zeros(n + 1), np.ones(T) / T], np.block([[A, -o, -I], [-A, o, -I]]), np.zeros(2 * T),
                np.r_[np.ones(n), np.zeros(T + 1)][None], [1], bounds=[(0, cap) if cap else (None, None)] * n + [(None, None)] + [(0, None)] * T, method="highs")
    assert s.status == 0; return s.x[:n], s.x[n]


R = pd.read_csv(PRICES, index_col=0, parse_dates=True).pct_change().dropna(); X = R[e.S]; Y = X[e.START:e.END]
rows = []
for c, x in [(c, Y[c].values) for c in e.S] + [("EW", Y.values.mean(1))]:
    s = np.sort(x); T = len(s); F = np.r_[0, np.cumsum(s)] / T; k = np.arange(T + 1) / T; gap = k * s.mean() - F
    assert np.isclose(2 * gap.max(), e.mad(x)) and np.isclose(2 * gap[T // 2], H(x)) and T % 2 == 0
    m = np.median(x); up, lo = np.maximum(x - m, 0).mean(), np.maximum(m - x, 0).mean()
    assert np.isclose(up + lo, H(x)) and np.isclose((up - lo) / (up + lo), e.G(x))
    rows.append((c, e.mad(x) * 1e4, H(x) * 1e4, 100 * (1 - H(x) / e.mad(x)), 100 * (x > x.mean()).mean(), up * 1e4, lo * 1e4, e.G(x), e.K(x), *mean_family(x)))
    assert np.isclose(m - np.sort(x)[:T // 2].mean() + x.mean() - m, H(x))  # H = mean minus the mean of the worst half
t = pd.DataFrame(rows, columns="fund MAD H excess% days_above_mean upper lower G K G_mean K_mean".split()); print(t.round(4).to_string()); t.round(6).to_csv(OUT / "two_centers.csv", index=False)

P = Y.values; w0 = np.ones(9) / 9
for nm, f in (("MAD", e.mad), ("H", H)): a = np.mean([f(P[:, i]) for i in range(9)]); print(f"{nm}: assets {a*1e4:.2f}, EW {f(P@w0)*1e4:.2f}, cancelled {100*(1-f(P@w0)/a):.2f}%")
so = np.sort(P, 0); print("re-stacked EW: MAD*", e.mad(so @ w0) * 1e4, "H*", H(so @ w0) * 1e4)

D = [i for i in pd.Series(np.arange(len(X)), index=X.index).groupby(X.index.to_period("M")).first() if i >= 252]
Dn = [i for i in D if i < X.index.searchsorted(pd.Timestamp("2025-12-31"))]
for cap in (.25, None):
    z, act, gm, gv, xm, xh = [], [], [], [], [], []
    e.CAP = cap or 1.; e.bnd[:] = [(0, cap)] * 9 if cap else [(None, None)] * 9
    for i in Dn:
        A = X.values[i - 252:i] * 100; w, m = min_h(A, cap); wm = e.min_mad(A)
        if cap: v = e.min_var(A / 100)
        else: C = np.linalg.inv(np.cov(A.T)); v = C.sum(1) / C.sum()
        z.append((np.abs(A @ w - m) < 1e-7).sum()); act.append(((w < 1e-9) | (w > cap - 1e-9)).sum() if cap else 0)
        gm.append(np.abs(w - wm).sum() / 2); gv.append(np.abs(w - v).sum() / 2); xm.append(e.mad(A @ w) / e.mad(A @ wm) - 1); xh.append(H(A @ wm) / H(A @ w) - 1)
    z, act = np.array(z), np.array(act)
    print("cap", cap, "| pinched days mean", z.mean().round(2), "sum with limits", np.unique(z + act, return_counts=True), "| weight moved vs min MAD(mean)", np.mean(gm).round(3), "vs min var", np.mean(gv).round(3),
          "| excess MAD of min H %", 100 * np.mean(xm), "excess H of min MAD %", 100 * np.mean(xh))

e.CAP = .25; e.bnd[:] = [(0, .25)] * 9
Wh = np.array([min_h(X.values[i - 252:i] * 100)[0] for i in D]); Wm = np.array([e.min_mad(X.values[i - 252:i] * 100) for i in D]); Wv = np.array([e.min_var(X.values[i - 252:i]) for i in D])
for nm, W in (("min H", Wh), ("min MAD", Wm), ("min var", Wv)):
    for f, st in e.FR.items():
        x, to = e.run(X, D, W, st); net, _ = e.run(X, D, W, st, 2e-4); c = np.cumprod(1 + x); cg = c[-1] ** (252 / len(x)) - 1; dd = (1 - c / np.maximum.accumulate(np.r_[1, c])[1:]).max()
        print(f"{nm:8s}{f:12s} growth {100*cg:.2f} net {100*(np.prod(1+net)**(252/len(x))-1):.2f} vol {x.std()*252**.5*100:.2f} MAD {e.mad(x)*1e4:.1f} H {H(x)*1e4:.2f} G {e.G(x):.3f} K {e.K(x):.3f} l5 {e.ES(x,.05)*100:.2f} l5/MAD {e.ES(x,.05)/e.mad(x):.2f} UL {e.U(x)/e.L(x):.3f} Calmar {cg/dd:.2f} turn {to:.2f}")
a, b = e.run(X, D, Wh, 1)[0], e.run(X, D, Wm, 1)[0]; ib = e.boot_index(len(a), np.random.default_rng(0))
f = lambda x: np.c_[x.std(1) * 252**.5 * 100, np.abs(x - x.mean(1)[:, None]).mean(1) * 1e4, np.abs(x - np.median(x, 1)[:, None]).mean(1) * 1e4, np.log1p(x).mean(1) * 25200]
d = np.vstack([f(a[i]) - f(b[i]) for i in np.array_split(ib, 20)]); print("min H minus min MAD, monthly: vol, MAD, H, growth", (f(a[None]) - f(b[None]))[0].round(3), np.percentile(d, [2.5, 97.5], 0).round(3).tolist())
Wk = np.array([e.STR["Krater, $\\theta=0.5$"](X.values[i - 252:i]) for i in D]); k5 = e.run(X, D, Wk, 1)[0]
es = lambda x: -np.sort(x, 1)[:, :int(np.ceil(.05 * x.shape[1]))].mean(1); hh = lambda x: np.abs(x - np.median(x, 1)[:, None]).mean(1); gg = lambda x: (x.mean(1) - np.median(x, 1)) / hh(x)
f2 = lambda x: np.c_[gg(x), es(x) / hh(x), np.log1p(x).mean(1) * 25200]
d = np.vstack([f2(k5[i]) - f2(a[i]) for i in np.array_split(ib, 20)]); print("krater .5 minus min H: G, l5/H, growth", (f2(k5[None]) - f2(a[None]))[0].round(3), np.percentile(d, [2.5, 97.5], 0).round(3).tolist())
EQ, _ = e.run(X, D, np.full((len(D), 9), 1 / 9), 1); print("equal weight H", H(EQ) * 1e4)

# ---------- figure (illustrative, skewed days)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
q = (np.arange(40) + .5) / 40; r = (-np.log(1 - q)) ** 1.15 - .9; T = 40; mu, m = r.mean(), np.median(r)
fig, ax = plt.subplots(1, 3, figsize=(7, 2.9), width_ratios=[1, 1, 1.35])
for a, c, ti, s in ((ax[0], mu, "Split at the mean:\nequal silhouettes", "a"), (ax[1], m, "Split at the median:\nequal heights", "b")):
    g, l = np.sort(r[r > c] - c), np.sort(c - r[r <= c])
    a.barh((np.arange(len(g)) + .5) / T, 2 * g, 1 / T, left=-g, color=BLUE, ec="white", lw=.3); a.barh(-(np.arange(len(l)) + .5) / T, 2 * l, 1 / T, left=-l, color=CLAY, ec="white", lw=.3)
    a.axhline(0, color="k", lw=.8); a.set(xlim=(-3.6, 5.6), ylim=(-.68, .56)); a.set_title(ti); a.axis("off")
    a.text(5.6, .06, f"{len(g)} days\nmean {g.sum()/T:.2f}", ha="right", va="bottom", fontsize=7.5); a.text(5.6, -.06, f"{len(l)} days\nmean {l.sum()/T:.2f}", ha="right", va="top", fontsize=7.5)
    a.text(0, 1.2, s, transform=a.transAxes, fontweight="bold", fontsize=10)
k = np.arange(T + 1) / T; gap = k * mu - np.r_[0, np.cumsum(np.sort(r))] / T; j = gap.argmax(); a = ax[2]
a.plot(k, gap, color="k", lw=1.6); a.plot([k[j]] * 2, [0, gap[j]], color=CLAY, lw=2); a.plot([.5, .5], [0, gap[T // 2]], color=BLUE, lw=2)
a.annotate("largest gap:\n½ MAD about mean", (k[j], gap[j]), (.74, gap[j] * 1.13), ha="left", va="center", color="#8A3F1E", fontsize=7.5); a.text(.48, .07, "gap at half:\n½ MAD about\nmedian", ha="right", va="center", color=BLUE, fontsize=7.5)
a.set(xlim=(0, 1.02), ylim=(0, gap[j] * 1.28), xlabel="Fraction of days, worst first", ylabel="Cylinder's fill minus vessel's"); a.text(-.2, 1.2, "c", transform=a.transAxes, fontweight="bold", fontsize=10)
# Shows: Mean or median: two vessels split at either center, and the gap between the fill curves of a cylinder and a vessel. Split at the mean, silhouettes are equal; split at the median, heights are equal.
# Methods:
# 1. Forty illustrative skewed days, not market data.
# 2. Radius is the distance from the mean (a) or the median (b); each part is sorted.
# 3. Panel c subtracts the running total of the sorted days from that of a constant with the same mean.
fig.tight_layout(); fig.savefig(out / "fig_two_centers.png", dpi=400); print("figure: MAD, H, G", e.mad(r), H(r), e.G(r), 2 * gap[j], 2 * gap[T // 2])
