"""One curve behind the risk and shape measures: the gap g(p) = p*mean - (sum of the worst fraction p of the returns).
Checks of the identities, sector table, cancelled share along the curve, minimum-Gini portfolio and the figure.
Usage: python code/s10_one_curve.py [--data data/etf_data] [--out output]"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog
import s04_empirical as e
from paths import PRICES, OUT, FIGURES

H = lambda x: np.abs(x - np.median(x)).mean()


def gap(x):
    """g at p = 0, 1/T, ..., 1; g is linear in between"""
    s = np.sort(x); T = len(s); return np.arange(T + 1) / T * s.mean() - np.r_[0, np.cumsum(s)] / T


def lratios(x):
    """lambda2, tau3, tau4 of the empirical distribution, from the re-stacked slices (last axis = days)"""
    s = np.sort(x, -1); T = s.shape[-1]; a, b = np.arange(T) / T, np.arange(1, T + 1) / T
    P = lambda *c: sum(k * (b**(j + 1) - a**(j + 1)) / (j + 1) for j, k in enumerate(c))  # exact integral over each slice
    l2, l3, l4 = s @ P(-1, 2), s @ P(1, -6, 6), s @ P(-1, 12, -30, 20)
    return l2, l3 / l2, l4 / l2




def check(x):
    T = len(x); assert T % 4 == 0; g = gap(x); p = np.arange(T + 1) / T; mu = x.mean(); s = np.sort(x)
    pm, gm = (p[1:] + p[:-1]) / 2, (g[1:] + g[:-1]) / 2
    I = lambda f: ((g[:-1] * f(p[:-1]) + 4 * gm * f(pm) + g[1:] * f(p[1:])) / 6).sum() / T
    A = I(lambda q: 1 + 0 * q); l2, t3, t4 = lratios(x); h, q1, q3 = g[T // 2], g[T // 4], g[3 * T // 4]
    c = I(lambda q: q) / A; v = I(lambda q: (q - .5)**2) / A; dg = np.diff(g) * T
    assert np.isclose(l2, 2 * A) and np.isclose(l2, np.abs(x[:, None] - x).mean() / 2 if T < 3000 else 2 * A)
    assert np.isclose(e.mad(x), 2 * g.max()) and np.isclose(H(x), 2 * h) and np.isclose(x.var(), (dg**2).mean()) and np.isclose(e.mad(x), np.abs(dg).mean())
    k = T // 20; assert np.isclose(-s[:k].mean() + mu, g[k] / (k / T))
    M = np.median(x); assert np.isclose(e.G(x), (dg[T // 2 - 1] + dg[T // 2]) / 2 / (2 * h)); assert np.isclose(e.K(x), (q1 + q3) / h - 1)
    assert np.isclose(t3, 3 * (2 * c - 1)) and np.isclose(t4, 30 * v - 1.5)
    assert np.isclose(2 * p[g.argmax()] - 1, 1 - 2 * (x > mu).mean())
    a = 1 + s; assert np.isclose(l2 / a.mean(), 2 * (a * (np.arange(T) + .5) / T).sum() / a.sum() - 1)  # center of mass of the re-stacked return vessel
    return dict(MAD=e.mad(x) * 1e4, H=H(x) * 1e4, l2=l2 * 1e4, G=e.G(x), tau3=t3, K=e.K(x), tau4=t4, l2_over_sd=l2 / x.std())


def min_gini(A, cap=.25):
    """minimum second L-moment (half the Gini mean difference), by cutting planes over orderings of the days"""
    A = A * 1000; T, n = A.shape; c = (2 * np.arange(1, T + 1) - T - 1) / T**2; w = np.ones(n) / n; rows = []; lo = -np.inf
    for _ in range(500):
        cut = c @ A[np.argsort(A @ w)]
        if cut @ w <= lo + 1e-7 * abs(cut @ w): return w
        rows.append(np.r_[cut, -1])
        s = linprog(np.r_[np.zeros(n), 1], np.array(rows), np.zeros(len(rows)), np.r_[np.ones(n), 0][None], [1], bounds=[(0, cap)] * n + [(None, None)], method="highs")
        w, lo = s.x[:n], s.x[n]
    raise RuntimeError("no convergence")


if __name__ == "__main__":
    rng = np.random.default_rng(0); [check(rng.standard_t(3, 400) * .01) for _ in range(5)]
    R = pd.read_csv(PRICES, index_col=0, parse_dates=True).pct_change().dropna(); X = R[e.S]; Y = X[e.START:e.END]; y = Y.values; w0 = np.ones(9) / 9
    y4 = y[: len(y) // 4 * 4]  # quarters need a multiple of four days: the last days are dropped for K only
    for j in range(9): check(y4[:, j])
    rows = []
    for c, x in list(zip(e.S, y.T)) + [("EW", y @ w0)]:
        l2, t3, t4 = lratios(x); rows.append((c, e.mad(x) * 1e4, H(x) * 1e4, l2 * 1e4, x.std() * 1e4, e.G(x), t3, e.K(x), t4))
    t = pd.DataFrame(rows, columns="fund MAD H lambda2 sd G tau3 K tau4".split()); print(t.round(4).to_string()); t.round(6).to_csv(OUT / "one_curve.csv", index=False)

    ga = np.mean([gap(x) for x in y.T], 0); gw = gap(y @ w0); p = np.arange(len(gw)) / (len(gw) - 1); assert (gw <= ga + 1e-15).all()
    sh = 100 * (1 - gw[1:-1] / ga[1:-1]); at = lambda q: sh[int(round(q * (len(gw) - 1))) - 1]
    print("cancelled share along the curve:", {q: round(at(q), 1) for q in (.001, .01, .05, .1, .25, .5, .75, .9, .95, .99, .999)})
    print("cancelled share by measure: sd", 100 * (1 - (y @ w0).std() / y.std(0).mean()), "MAD", 100 * (1 - e.mad(y @ w0) / np.mean([e.mad(x) for x in y.T])), "lambda2", 100 * (1 - lratios(y @ w0)[0] / lratios(y.T)[0].mean()))
    ib = e.boot_index(len(y), np.random.default_rng(1)); pr = {q: [] for q in (.05, .5, .95)}; l2b = []
    prev = R.SPY.rolling(21).std().shift(1).reindex(Y.index).values; hi = prev > np.nanquantile(prev, .9)
    for nm, m in (("calm 90%", ~hi), ("turbulent 10%", hi)): z = y[m]; print(nm, "lambda2 cancelled share", 100 * (1 - lratios(z @ w0)[0] / lratios(z.T)[0].mean()))
    for i in ib[:1000]:
        z = y[i]; a_, b_ = np.mean([gap(x) for x in z.T], 0), gap(z @ w0); n_ = len(b_) - 1
        for q in pr: k = int(round(q * n_)); pr[q].append(100 * (1 - b_[k] / a_[k]))
        l2b.append(100 * (1 - b_.sum() / a_.sum()))
    print("intervals", {q: np.percentile(v, [2.5, 97.5]).round(1).tolist() for q, v in pr.items()}, "lambda2", np.percentile(l2b, [2.5, 97.5]).round(1), "5% minus 50%", np.percentile(np.subtract(pr[.05], pr[.5]), [2.5, 97.5]).round(1), "5% minus 95%", np.percentile(np.subtract(pr[.05], pr[.95]), [2.5, 97.5]).round(1))

    # ---- portfolios, 252-day window, monthly
    D = [i for i in pd.Series(np.arange(len(X)), index=X.index).groupby(X.index.to_period("M")).first() if i >= e.LB]
    W = {k: np.array([f(X.values[i - 252:i]) for i in D]) for k, f in {"min lambda2": min_gini, "min MAD": e.min_mad, "min variance": e.min_var, "krater .5": e.STR["Krater, $\\theta=0.5$"]}.items()}
    for k in ("min MAD", "min variance"): print("capital moved from min lambda2 to", k, np.abs(W[k] - W["min lambda2"]).sum(1).mean() / 2)
    q = {}
    for k, v in W.items():
        x, to = e.run(X, D, v, 1); net, _ = e.run(X, D, v, 1, 2e-4); q[k] = x; cp = np.cumprod(1 + x); cg = cp[-1]**(252 / len(x)) - 1; dd = (1 - cp / np.maximum.accumulate(np.r_[1, cp])[1:]).max(); l2, t3, t4 = lratios(x)
        print(f"{k:13s} growth {100*cg:.1f} net {100*(np.prod(1+net)**(252/len(x))-1):.1f} vol {x.std()*252**.5*100:.1f} MAD {e.mad(x)*1e4:.1f} l2 {l2*1e4:.2f} G {e.G(x):.3f} tau3 {t3:.3f} K {e.K(x):.3f} tau4 {t4:.3f} l5 {e.ES(x,.05)*100:.2f} l5/MAD {e.ES(x,.05)/e.mad(x):.2f} UL {e.U(x)/e.L(x):.3f} Calmar {cg/dd:.2f} turn {to:.2f}")
    ib = e.boot_index(len(q["min MAD"]), np.random.default_rng(0)); f = lambda x: np.c_[lratios(x)[1], lratios(x)[2]]
    for a_, b_ in (("krater .5", "min MAD"),):
        d = np.vstack([f(q[a_][i]) - f(q[b_][i]) for i in np.array_split(ib, 20)]); print(a_, "minus", b_, "tau3, tau4:", (f(q[a_][None]) - f(q[b_][None]))[0].round(4), np.percentile(d, [2.5, 97.5], 0).round(4).tolist())

    # robustness of the L-skewness of target portfolios: schedules, halves of the sample, other targets
    W["cylinder"] = np.array([e.STR["Cylinder target"](X.values[i - 252:i]) for i in D]); W["krater .25"] = np.array([e.STR["Krater, $\\theta=0.25$"](X.values[i - 252:i]) for i in D]); W["krater .75"] = np.array([e.STR["Krater, $\\theta=0.75$"](X.values[i - 252:i]) for i in D])
    W["equal"] = np.full((len(D), 9), 1 / 9)
    def diff(u, v, nm):
        ib = e.boot_index(len(u), np.random.default_rng(0)); g3 = lambda x: np.c_[lratios(x)[1], lratios(x)[2]]
        d = np.vstack([g3(u[i]) - g3(v[i]) for i in np.array_split(ib, 20)]); o = (g3(u[None]) - g3(v[None]))[0]; c = np.percentile(d, [2.5, 97.5], 0)
        print(f"{nm:34s} tau3 {o[0]:+.4f} [{c[0,0]:+.4f},{c[1,0]:+.4f}]  tau4 {o[1]:+.4f} [{c[0,1]:+.4f},{c[1,1]:+.4f}]")
    for f, st in e.FR.items():
        r = {k: e.run(X, D, v, st)[0] for k, v in W.items()}
        for k in ("krater .25", "krater .5", "krater .75", "cylinder"): diff(r[k], r["min MAD"], f"{f}: {k} - min MAD")
        if st == 1:
            h = 3269 if len(r["equal"]) > 6000 else len(r["equal"]) // 2; h = (X.index[D[0]:] < "2013-01-01").sum()
            for nm, sl in (("2000-12", slice(None, h)), ("2013-25", slice(h, None))): diff(r["krater .5"][sl], r["min MAD"][sl], f"{nm}: krater .5 - min MAD")
            diff(r["krater .5"], r["min variance"], "krater .5 - min variance"); diff(r["krater .5"], r["equal"], "krater .5 - equal weight")

    # does shape persist from year to year across the sectors?
    yr = [Y.loc[str(a)].values for a in range(1999, 2026)]; M = {k: np.array([[g(x) for x in z.T] for z in yr]) for k, g in dict(lambda2=lambda x: lratios(x)[0], G=e.G, tau3=lambda x: lratios(x)[1], K=e.K, tau4=lambda x: lratios(x)[2]).items()}
    for k, m in M.items(): rc = [pd.Series(m[a]).corr(pd.Series(m[a + 1]), method="spearman") for a in range(26)]; print("rank correlation of sectors, one year with the next:", k, round(np.mean(rc), 2), "s.e.", round(np.std(rc, ddof=1) / 26**.5, 2))

    # ---- figure (a, b: illustrative skewed days; c: the ETFs)
    # Shows: One curve: a filling vessel, the gap between its fill and its cylinder's, and the same gap for sector ETFs. The equal-weight portfolio's gap lies below the sectors' average at every fraction of days.
    # Methods:
    # 1. Panels a and b use forty illustrative skewed days, sorted; slice area is one plus a magnified return.
    # 2. The gap is the running total of a cylinder of equal capacity minus that of the sorted days.
    # 3. Panel c uses daily returns of nine sector funds and of their equal-weight portfolio, in basis points per day.
    C, B, GR = e.CLAY, e.BLUE, e.GREY
    q = (np.arange(40) + .5) / 40; r = (-np.log(1 - q)) - 1; r -= r.mean(); g = gap(r); pp = np.arange(41) / 40
    fig, ax = plt.subplots(1, 3, figsize=(7, 2.75), width_ratios=[.8, 1.35, 1.25])
    a = ax[0]; A = np.sqrt(1 + .75 * r / 1.02); k = 20
    a.barh((np.arange(40) + .5) / 40, 2 * A, 1 / 40, left=-A, color=[C if j < k else "#E3CBBE" for j in range(40)], ec="white", lw=.3); a.plot([-1, -1, 1, 1, -1], [0, 1, 1, 0, 0], "k--", lw=1)
    a.axhline(.5, color=B, lw=1); a.set(xlim=(-2.1, 2.1), ylim=(-.02, 1.02)); a.axis("off"); a.text(0, -.06, "filled to $p=½$", ha="center", va="top", fontsize=7.5); a.set_title("The vessel", pad=6)
    a = ax[1]; a.fill_between(pp, g, color="#EFE3DB"); a.plot(pp, g, color="k", lw=1.6); j = g.argmax(); cm = np.trapezoid(g * pp, pp) / np.trapezoid(g, pp)
    a.plot([pp[j]] * 2, [0, g[j]], color=C, lw=1.8); a.plot([.5, .5], [0, g[20]], color=B, lw=1.8)
    for x_ in (10, 30): a.plot(pp[x_], g[x_], "o", color=B, ms=4)
    a.plot(cm, -.012, "^", color="k", ms=6, clip_on=False); a.set(xlim=(0, 1), ylim=(-.022, .47), xlabel="Fraction $p$ of days, worst first", ylabel="Gap $g(p)$"); a.set_title("The gap")
    a.annotate("height:\n½ MAD", (pp[j], g[j]), (.70, .425), color="#8A3F1E", fontsize=7.5, va="center"); a.text(.485, .165, "at half:\n½ $H$", color=B, ha="right", va="center", fontsize=7.5); a.text(.30, .06, "area: ½ $\\lambda_2$", ha="center", fontsize=7.5)
    a = ax[2]; Ps = np.arange(len(gw)) / (len(gw) - 1)
    for x in y.T: a.plot(Ps, gap(x) * 1e4, color="#D3CDC8", lw=.7)
    a.plot(Ps, ga * 1e4, color=C, lw=1.6); a.plot(Ps, gw * 1e4, color=B, lw=1.6); a.fill_between(Ps, gw * 1e4, ga * 1e4, color="#F3E4DA", zorder=0)
    for y_, c_, t_ in ((20, "#8A3F1E", "average of sectors"), (13, B, "equal weight"), (6, "#7A736D", "single sectors")): a.text(.5, y_, t_, color=c_, ha="center", va="center", fontsize=7.5)
    a.set(xlim=(0, 1), ylim=(0, 68), xlabel="Fraction $p$ of days, worst first", ylabel="Gap $g(p)$ (basis points)"); a.set_title("Nine sector ETFs")
    for a, s_ in zip(ax, "abc"): a.text(-.02 if s_ == "a" else -.2, 1.08, s_, transform=a.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGURES / "fig_one_curve.png", dpi=400); plt.close(fig)
