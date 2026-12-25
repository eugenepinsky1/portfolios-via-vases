"""Double vessels of the sectors, cancelled shares, and the out-of-sample test of target shapes.

Usage: python code/s04_empirical.py [--data data/etf_data] [--out output]
Input: daily adjusted closes, columns Date, SPY and the nine sector ETFs. Imported by s05, s06 and s07.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import PRICES, FIGURES, TABLES
from scipy.optimize import linprog, minimize

START, END, LB, CAP, BLOCK, NBOOT = "1999-01-04", "2025-12-30", 252, .25, 21, 2000
S = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]
NAME = dict(SPY="S\\&P 500", XLB="Materials", XLE="Energy", XLF="Financials", XLI="Industrials", XLK="Technology",
            XLP="Cons.\\ staples", XLV="Health care", XLU="Utilities", XLY="Cons.\\ discretionary", EW="Equal weight")
CLAY, BLUE, GREY = "#B5562B", "#2F5D8A", "#6B6B6B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False})
n = len(S); bnd = [(0, CAP)] * n
U = lambda x: np.maximum(x, 0).mean()
L = lambda x: np.maximum(-x, 0).mean()
mad = lambda x: np.abs(x - x.mean()).mean()


def G(x):
    m = np.median(x); return (x.mean() - m) / np.abs(x - m).mean()


def K(x):
    s = np.sort(x); h = len(s) // 2; a, b = s[:h], s[-h:]
    return (np.abs(a - np.median(a)).mean() + np.abs(b - np.median(b)).mean()) / 2 / np.abs(s - np.median(s)).mean()


def ES(x, p):
    return -np.sort(x)[:int(np.ceil(p * len(x)))].mean()


# ---------- portfolios ----------
def min_mad(A):
    T = len(A); D = A - A.mean(0); I = np.eye(T)
    s = linprog(np.r_[np.zeros(n), np.ones(T) / T], np.block([[D, -I], [-D, -I]]), np.zeros(2 * T),
                np.r_[np.ones(n), np.zeros(T)][None], [1], bounds=bnd + [(0, None)] * T, method="highs")
    assert s.status == 0; return s.x[:n]


def min_var(A):
    C = np.cov(A.T) * 1e4
    return minimize(lambda w: w @ C @ w, np.ones(n) / n, jac=lambda w: 2 * C @ w, bounds=bnd,
                    constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
                    options={"ftol": 1e-12, "maxiter": 500}).x


def target(A, q):
    """Fit a target vessel; the T dominance constraints are added as cuts over worst-k-day sets."""
    A, q = A * 1000, np.asarray(q) * 1000  # the solver's tolerance is absolute
    T = len(A); FT = np.cumsum(np.sort(q)); k = np.arange(1, T + 1); w = np.ones(n) / n; rows, rhs, cl = [], [], None
    for it in range(300):
        cum = np.cumsum(A[np.argsort(A @ w)], 0); gap = (FT - cum @ w) / k
        if it and gap.max() <= cl + 2e-6: return w
        for j in np.argsort(-gap)[:40]:
            if it == 0 or gap[j] > cl + 1e-6: rows.append(-np.r_[cum[j] / k[j], 1]); rhs.append(-FT[j] / k[j])
        s = linprog(np.r_[np.zeros(n), 1], np.array(rows), rhs, np.r_[np.ones(n), 0][None], [1],
                    bounds=bnd + [(None, None)], method="highs")
        assert s.status == 0; w, cl = np.clip(s.x[:n], 0, CAP), s.x[n]; w = w / w.sum()
    raise RuntimeError("no convergence")


def bent(b, th, low):
    q = np.sort(b); m = np.median(q); return np.where(q < m if low else q > m, m + th * (q - m), q)


STR = {"Equal weight": lambda A: np.ones(n) / n, "Minimum variance": min_var, "Nearest cylinder (min.\\ MAD)": min_mad,
       "Krater, $\\theta=0.25$": lambda A: target(A, bent(A.mean(1), .25, True)),
       "Krater, $\\theta=0.5$": lambda A: target(A, bent(A.mean(1), .5, True)),
       "Krater, $\\theta=0.75$": lambda A: target(A, bent(A.mean(1), .75, True)),
       "Lekythos, $\\theta=0.5$": lambda A: target(A, bent(A.mean(1), .5, False)),
       "Cylinder target": lambda A: target(A, np.zeros(len(A)))}
REF = "Nearest cylinder (min.\\ MAD)"
FR = {"Monthly": 1, "Quarterly": 3, "Semi-annual": 6, "Annual": 12}


def run(X, D, W, step, cost=0.):
    out, w0, to = [], None, []
    for a in range(0, len(D), step):
        i, e = D[a], D[a + step] if a + step < len(D) else len(X)
        v = np.cumprod(1 + X.values[i:e], 0) * W[a]; tot = v.sum(1); p = np.r_[tot[0], tot[1:] / tot[:-1]] - 1
        if w0 is not None: t = np.abs(W[a] - w0).sum(); to.append(t); p[0] = (1 + p[0]) * (1 - cost * t) - 1
        w0 = v[-1] / tot[-1]; out.append(p)
    return pd.Series(np.concatenate(out), index=X.index[D[0]:])[:END].values, np.mean(to)


def boot_index(N, rng):
    return (rng.integers(0, N, (NBOOT, N // BLOCK + 1))[:, :, None] + np.arange(BLOCK)).reshape(NBOOT, -1)[:, :N] % N


def stats(x):
    N = x.shape[1]; m = np.median(x, 1); mu = x.mean(1); k = int(np.ceil(.05 * N))
    es = -np.partition(x, k - 1, 1)[:, :k].mean(1)
    return np.c_[(mu - m) / np.abs(x - m[:, None]).mean(1), es * 100, es / np.abs(x - mu[:, None]).mean(1),
                 np.log1p(x).mean(1) * 25200]


if __name__ == "__main__":
    R = pd.read_csv(PRICES, index_col=0, parse_dates=True).pct_change().dropna()
    X = R[S]; Y = X[START:END]; y = Y.values; p = y.mean(1); gross = np.abs(y).mean(1)

    # ---- double vessels
    rows = []
    for c, x in list(zip(S, y.T)) + [("EW", p)]:
        if c == "EW": rows.append("\\midrule")
        rows.append(f"{NAME[c]}{'' if c == 'EW' else f' ({c})'} & {100*np.mean(x>0):.1f} & {U(x)*1e4:.1f} & {L(x)*1e4:.1f} & {U(x)/L(x):.3f} & {mad(x)*1e4:.1f} & {mad(x)/x.std():.3f}\\\\")
    (TABLES / "sectors.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    C = (gross - np.abs(p)) / 2
    print("mean U, L, C (bp):", np.mean([U(x) for x in y.T]) * 1e4, np.mean([L(x) for x in y.T]) * 1e4, C.mean() * 1e4)

    # ---- cancelled share by group of days
    rng = np.random.default_rng(1); ib = boot_index(len(y), rng)
    def share(m):
        a, b = np.where(m, gross, 0), np.where(m, np.abs(p), 0)
        return 1 - b.sum() / a.sum(), 1 - b[ib].sum(1) / a[ib].sum(1)
    same = R.SPY.abs().reindex(Y.index).values; prev = R.SPY.rolling(21).std().shift(1).reindex(Y.index).values
    dec = {}
    for nm, v in (("same", same), ("prev", prev)):
        hi = np.nanquantile(v, .9); a, b = share(v <= hi), share(v > hi)
        print(nm, "calm 90%", a[0], np.percentile(a[1], [2.5, 97.5]), "top 10%", b[0], np.percentile(b[1], [2.5, 97.5]),
              "difference", np.percentile(a[1] - b[1], [2.5, 97.5]))
        g = pd.qcut(v, 10, labels=False); r = [share(g == k) for k in range(10)]
        dec[nm] = np.array([[q[0], *np.percentile(q[1], [2.5, 97.5])] for q in r]) * 100
    al = share(np.ones(len(y), bool)); print("all days", al[0], np.percentile(al[1], [2.5, 97.5]))
    yr = pd.Series({a: 100 * (1 - np.abs(p[Y.index.year == a]).sum() / gross[Y.index.year == a].sum()) for a in sorted(set(Y.index.year))})
    print("years", yr.round(1).to_dict())

    fig, ax = plt.subplots(1, 4, figsize=(7, 3))
    for a, (c, x) in zip(ax, [("Consumer staples", Y.XLP.values), ("Energy", Y.XLE.values), ("Financials", Y.XLF.values), ("Equal weight", p)]):
        up, dn = np.sort(x[x > 0]) * 100, np.sort(-x[x <= 0]) * 100; N = len(x)
        for q, sg, col in ((up, 1, BLUE), (dn, -1, CLAY)):
            h = sg * np.arange(1, len(q) + 1) / N; a.fill_betweenx(h, -q, q, color=col, lw=0)
        a.axhline(0, color="k", lw=.8); a.set(xlim=(-7, 7), ylim=(-.51, .57), title=c, xticks=[-5, 0, 5], xticklabels=["5%", "0", "5%"])
        a.spines["left"].set_visible(False); a.set_yticks([])
        a.text(.5, -.17, f"gains {U(x)*1e4:.0f} bp\nlosses {L(x)*1e4:.0f} bp", transform=a.transAxes, ha="center", va="top")
    fig.tight_layout(); fig.savefig(FIGURES / "fig_sector_vases.png", dpi=400); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7, 2.7), width_ratios=[1, 1.15]); k = np.arange(1, 11)
    for nm, col, mk, lab in (("same", GREY, "s", "Same day's S&P 500 move"), ("prev", CLAY, "o", "Previous 21 days' volatility")):
        d = dec[nm]; ax[0].errorbar(k, d[:, 0], [d[:, 0] - d[:, 1], d[:, 2] - d[:, 0]], color=col, marker=mk, ms=4, lw=1.2, capsize=2, label=lab)
    ax[0].set(xlabel="Days in ten groups, calm to turbulent", ylabel="Cancelled share (%)", ylim=(0, 75), xticks=k); ax[0].legend(loc="upper right")
    ax[1].bar(yr.index, yr.values, color=[CLAY if a in (2008, 2009, 2010, 2011, 2020) else "#9DB4CB" for a in yr.index], width=.75)
    ax[1].set(xlabel="Year", ylabel="Cancelled share (%)", ylim=(0, 45), xticks=range(2000, 2026, 5))
    ax[1].text(2009.5, 18, "2008–11", ha="center", color="#8A3F1E"); ax[1].text(2020, 14, "2020", ha="center", color="#8A3F1E")
    for a, s in zip(ax, "ab"): a.text(-.13, 1.03, s, transform=a.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGURES / "fig_cancellation.png", dpi=400); plt.close(fig)

    # ---- targets, out of sample
    D = [i for i in pd.Series(np.arange(len(X)), index=X.index).groupby(X.index.to_period("M")).first() if i >= LB]
    W = {s: np.array([f(X.values[i - LB:i]) for i in D]) for s, f in STR.items()}
    P, T = {}, {}
    for s in STR:
        for f, st in FR.items(): P[s, f], T[s, f] = run(X, D, W[s], st)
    ib = boot_index(len(P[REF, "Monthly"]), np.random.default_rng(0))
    bt = {q: (stats(x[None])[0], np.vstack([stats(x[i]) for i in np.array_split(ib, 20)])) for q, x in P.items()}
    rows = []
    for s in STR:
        x = P[s, "Monthly"]; c = np.cumprod(1 + x); cg = c[-1] ** (252 / len(x)) - 1
        dd = (1 - c / np.maximum.accumulate(np.r_[1, c])[1:]).max(); net, _ = run(X, D, W[s], 1, 2e-4)
        rows.append(f"{s} & {100*cg:.1f} & {100*(np.prod(1+net)**(252/len(x))-1):.1f} & {x.std()*252**.5*100:.1f} & {mad(x)*1e4:.1f} & ${G(x):.3f}$ & {ES(x,.05)*100:.2f} & {ES(x,.05)/mad(x):.2f} & {U(x)/L(x):.3f} & {cg/dd:.2f} & {T[s,'Monthly']:.2f}\\\\")
    (TABLES / "targets.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    show = [("Krater, $\\theta=0.25$", "Krater 0.25"), ("Krater, $\\theta=0.5$", "Krater 0.5"), ("Krater, $\\theta=0.75$", "Krater 0.75"), ("Lekythos, $\\theta=0.5$", "Lekythos 0.5"), ("Cylinder target", "Cylinder target")]
    fig, ax = plt.subplots(1, 3, figsize=(7, 2.9), sharey=True); marks = "osD^"
    cols = [CLAY, "#D08A5F", BLUE, "#7D9CBC"]
    for a, j, t in zip(ax, (0, 2, 3), ("MAD skewness", "Worst-5% loss ÷ MAD", "Log growth (% a year)")):
        for i, (s, _) in enumerate(show):
            for q, f in enumerate(FR):
                d = bt[s, f][0][j] - bt[REF, f][0][j]; lo, hi = np.percentile(bt[s, f][1][:, j] - bt[REF, f][1][:, j], [2.5, 97.5])
                a.errorbar(d, -i + .27 - .18 * q, xerr=[[max(d - lo, 0)], [max(hi - d, 0)]], fmt=marks[q], color=cols[q], ms=3.5, lw=1, label=f if i == 0 else None)
        a.axvline(0, color="k", lw=.8, ls="--"); a.set_title(t)
    ax[0].set(yticks=[-i for i in range(len(show))], yticklabels=[t for _, t in show]); ax[1].set_xlabel("Difference from the nearest-cylinder portfolio, with 95% interval")
    for a, s in zip(ax, "abc"): a.text(-.02, 1.12, s, transform=a.transAxes, fontweight="bold", fontsize=10, ha="right")
    h, l = ax[0].get_legend_handles_labels(); fig.tight_layout(rect=(0, .07, 1, 1)); fig.legend(h, l, loc="lower center", ncol=4)
    fig.savefig(FIGURES / "fig_targets_test.png", dpi=400); plt.close(fig)
    for f in FR: print(f, "krater 0.5 vs nearest cylinder:", (bt["Krater, $\\theta=0.5$", f][0] - bt[REF, f][0]).round(4),
                       np.percentile(bt["Krater, $\\theta=0.5$", f][1] - bt[REF, f][1], [2.5, 97.5], 0).round(4).tolist())
    fits = [s for s in STR if s.startswith("Krater")] + [REF]
    for j, m in ((None, "volatility (% a year)"), (0, "MAD skewness"), (1, "worst-5% loss (%)"), (2, "worst-5% loss / MAD")):
        v = np.array([[P[s, f].std() * 252**.5 * 100 if j is None else bt[s, f][0][j] for f in FR] for s in fits])
        print(m, "range across targets", np.ptp(v, 0).mean().round(3), "across schedules", np.ptp(v, 1).mean().round(3))
