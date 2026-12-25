"""Section "Clay and Glaze": checks on the ETF data and the figures (schematic). Usage: python code/s06_clay_glaze.py [--data data/etf_data] [--out output]"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import PRICES, FIGURES as out
import s04_empirical as e
CLAY, BLUE, GREY = "#B5562B", "#2F5D8A", "#8A8A8A"

# ---------- ETF data: pinched days, and distance between the two optima
X = pd.read_csv(PRICES, index_col=0, parse_dates=True).pct_change().dropna()[e.S]
D = [i for i in pd.Series(np.arange(len(X)), index=X.index).groupby(X.index.to_period("M")).first() if 252 <= i < X.index.searchsorted(pd.Timestamp("2025-12-31"))]
for cap in (.25, None):
    e.CAP = cap or 1.; e.bnd[:] = [(0, cap or 1.)] * 9 if cap else [(None, None)] * 9
    z, act, gap, zv, dm, dv = [], [], [], [], [], []
    for i in D:
        A = X.values[i - 252:i]; w, v = e.min_mad(A * 100), None; d = np.abs((A - A.mean(0)) @ w)
        if cap: v = e.min_var(A)
        else:
            C = np.linalg.inv(np.cov(A.T)); v = C.sum(1) / C.sum()
        z.append((d < 1e-9).sum()); act.append(((w < 1e-9) | (w > cap - 1e-9)).sum() if cap else 0); gap.append(np.abs(w - v).sum() / 2)
        zv.append((np.abs((A - A.mean(0)) @ v) < 1e-9).sum()); dm.append(e.mad(A @ v) / e.mad(A @ w) - 1); dv.append((A @ w).std() / (A @ v).std() - 1)
    z, act = np.array(z), np.array(act)
    print("cap", cap, "windows", len(D), "| pinched days: mean", z.mean().round(2), "min", z.min(), "max", z.max(), "| weights at a limit", act.mean().round(2), "| sum", np.unique(z + act, return_counts=True),
          "| pinched days of min variance", max(zv), "| weight moved between optima", np.mean(gap).round(3), "| excess MAD of min var %", 100 * np.mean(dm), "| excess sd of min MAD %", 100 * np.mean(dv))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})

# ---------- Figures A and B: diversification in vases (top) and in one day's discs (bottom); schematic, 41 days
# The paper sets museum photographs above the drawings; they are not part of this repository.
from matplotlib.patches import FancyArrowPatch, Polygon
N = 41; y = (np.arange(N) + .5) / N
b = np.sin(np.pi * y); b = (b - b.mean()) / (b.max() - b.mean())       # moves from the mean: average zero, +1 on the middle day
KAPPA, H = .4, 2.9                                                      # slice area = 1 + KAPPA * move; height of a vase
mad_ = lambda d: np.abs(d).mean()


def vase(a, cx, d, col, kind):
    """body: one slice per day; foot, neck and handles are ornament and drawn pale"""
    r = np.sqrt(1 + KAPPA * d) * .92; h = H / N; pale = dict(fc="#EFE9E3", ec="#8C8279", lw=.8)
    P = lambda pts: a.add_patch(Polygon([(cx + x, v) for x, v in pts] + [(cx - x, v) for x, v in pts[::-1]], closed=True, zorder=1, **pale))
    C = lambda p, q, rad: a.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-", color="#8C8279", lw=2.6, zorder=0))
    if kind == "amphora":
        for s in (-1, 1): C((cx + s * .36, H + .52), (cx + s * r[int(.86 * N)] * .97, .86 * H), -s * .75)
        P([(r[-1], H), (.36, H + .16), (.33, H + .48), (.5, H + .62), (.5, H + .68)]); P([(r[0], 0), (.42, -.1), (.62, -.24)])
    if kind == "kylix":
        for s in (-1, 1): C((cx + s * r[int(.78 * N)] * .97, .76 * H), (cx + s * (r[-1] + .5), H + .08), s * .35)
        P([(r[-1], H), (r[-1] * 1.03, H + .09)]); P([(r[0], 0), (r[0] * 1.05, -.12)])
    if kind == "lekythos":
        C((cx + .13, H + .5), (cx + r[-1] * .8, H + .08), -.75)
        P([(r[-1], H), (.8, H + .1), (.17, H + .24), (.14, H + .46), (.3, H + .54), (.36, H + .68)]); P([(r[0], 0), (.45, -.1), (.62, -.14), (.62, -.24)])
    a.barh(y * H, 2 * r, h, left=cx - r, color=col, ec="white", lw=.3, zorder=3)
    a.plot(cx + .92 * np.array([-1, -1, 1, 1, -1]), H * np.array([0, 1, 1, 0, 0]), "k--", lw=.9, zorder=4)
    k = N // 2; a.barh(y[k] * H, 2 * r[k], h * 1.5, left=cx - r[k], color="#FFD24D", ec="k", lw=.7, zorder=5)


X0, X1, cx = -2.3, 10.2, (0., 3.5, 8.1)
for z, d2, kinds, name in ((.6, .6 * b, ("amphora", "amphora", "amphora"), "fig_same_shape.png"),
                           (-.6, -.6 * b + .3 * (2 * y - 1), ("amphora", "kylix", "lekythos"), "fig_opposite_shapes.png")):  # the kylix is wider at the bowl than at the foot
    fig = plt.figure(figsize=(5.6, 5.6 * 7.6 / (X1 - X0))); a = fig.add_axes([0, 0, 1, 1]); a.set(xlim=(X0, X1), ylim=(-3.85, 3.75)); a.axis("off")
    D = (b, d2, (b + d2) / 2); assert abs(D[2].mean()) < 1e-12
    print(name, "MAD", [round(mad_(d), 3) for d in D], "sd", [round(d.std(), 3) for d in D])
    for c, d, col, kd in zip(cx, D, (CLAY, BLUE, GREY), kinds):
        vase(a, c, d, col, kd); m = d[N // 2]; cy = -2.0
        a.text(c, -.32, f"MAD {mad_(d):.2f}%", ha="center", va="top", fontsize=8)
        a.add_patch(plt.Circle((c, cy), .95 * abs(m), fc=col, ec="k", lw=1.1, alpha=.9))
        a.text(c, cy - 1.05, f"move {m:+.1f}%\narea {np.pi*m*m:.2f}, rim {2*np.pi*abs(m):.2f}".replace("-", "−"), ha="center", va="top", fontsize=7.5)
    for v in (H / 2, -2.0): a.text(1.8, v, "+", ha="center", va="center", fontsize=13); a.annotate("", (6.45, v), (5.15, v), arrowprops=dict(arrowstyle="->", lw=1.3))
    for v, t in ((H / 2, "Return vessel\n(all days)"), (-2.0, "Centered vessel\n(one day, yellow)")): a.text(-1.85, v, t, rotation=90, ha="center", va="center", fontsize=8, color="#4A4A4A")
    fig.savefig(out / name, dpi=400); plt.close(fig)

# ---------- Figure B: moving the weight
r1 = np.array([1.9, -1.5, .6, -.4, 1.1, -.8, .3, -2.6, .9, .5]); r2 = np.array([-.7, .9, .8, -1.1, .4, .5, -1.0, -.9, 1.3, -.2]); r1, r2 = r1 - r1.mean(), r2 - r2.mean()
W = np.linspace(0, 1, 2001); P = np.outer(W, r1) + np.outer(1 - W, r2); V, M = np.pi * (P**2).mean(1), 2 * np.pi * np.abs(P).mean(1); wv, wm = W[V.argmin()], W[M.argmin()]
print("schematic: min volume at", wv, "min wall at", wm, "radii at min wall", np.sort(np.abs(P[M.argmin()])).round(3))
fig = plt.figure(figsize=(7, 4.1)); gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], hspace=.5)
show = sorted([0, wv, wm, .75, 1.]); names = {0: "All asset 2", 1.: "All asset 1", wv: "Least clay", wm: "Least glaze", .75: "75% asset 1"}
for j, w in enumerate(show):
    a = fig.add_subplot(gs[0, j]); d = np.sort(np.abs(w * r1 + (1 - w) * r2)); k = np.arange(10)
    a.barh(k + .5, 2 * d, 1, left=-d, color=CLAY if w == wv else BLUE if w == wm else "#B9B9B9", ec="white", lw=.5); a.plot([0, 0], [0, 10], color="k", lw=.6)
    a.set(xlim=(-2.6, 2.6), ylim=(0, 10.2), title=names[w] + (f"\n({w:.0%} asset 1)" if w in (wv, wm) else "\n")); a.axis("off")
    if j == 0: a.text(-.1, 1.22, "a", transform=a.transAxes, fontweight="bold", fontsize=10)
g2 = gs[1, :].subgridspec(1, 2, wspace=.28)
for j, (y, w0, c, t, s) in enumerate(((V, wv, CLAY, "Volume (clay)", "b"), (M, wm, BLUE, "Wall area (glaze)", "c"))):
    a = fig.add_subplot(g2[j]); a.plot(100 * W, y, color=c, lw=1.8); a.plot(100 * w0, y.min(), "o", color=c, ms=6)
    if j == 1:
        for wk in [-r2[t_] / (r1[t_] - r2[t_]) for t_ in range(10)]:
            if 0 < wk < 1: a.plot(100 * wk, np.interp(wk, W, y), "|", color="k", ms=8)
    a.set(xlabel="Weight of asset 1 (%)", ylabel=t, xlim=(0, 100)); a.text(-.13, 1.04, s, transform=a.transAxes, fontweight="bold", fontsize=10)
fig.subplots_adjust(left=.08, right=.98, top=.88, bottom=.11); fig.savefig(out / "fig_weight_path.png", dpi=400); plt.close(fig)

# ---------- Figure C: ball and diamond
A, B = np.array([-.55, 1.45]), np.array([2.3, .25]); u = B - A; f = A - u * (A @ u) / (u @ u); s0 = -A[0] / u[0]; g = A + s0 * u
print("ball touches", f, "diamond touches", g, "check L1", min(np.abs(A + q * u).sum() for q in np.linspace(0, 1, 4001)), np.abs(g).sum())
fig, ax = plt.subplots(1, 2, figsize=(7, 3.1))
for a, q, c, t, s in zip(ax, (f, g), (CLAY, BLUE), ("Markowitz: a ball grows", "Minimum MAD: a diamond grows"), "ab"):
    for k in (.4, .7, 1.):
        r = k * (np.linalg.norm(f) if s == "a" else np.abs(g).sum())
        a.add_patch(plt.Circle((0, 0), r, fc="none", ec=c, lw=1.6 if k == 1 else .8, alpha=1 if k == 1 else .5) if s == "a" else plt.Polygon([(r, 0), (0, r), (-r, 0), (0, -r)], fc="none", ec=c, lw=1.6 if k == 1 else .8, alpha=1 if k == 1 else .5))
    a.plot(*np.c_[A, B], color="k", lw=1.8); a.plot(*np.c_[A, B], "ks", ms=5); a.plot(*q, "o", color=c, ms=8, zorder=5)
    a.text(A[0] - .1, A[1] + .1, "asset 1", ha="right"); a.text(B[0], B[1] + .13, "asset 2", ha="center", va="bottom")
    a.annotate("least clay" if s == "a" else "least glaze:\nno move on day 1", q, (1.0, 1.75), arrowprops=dict(arrowstyle="-", lw=.7), ha="left", va="center")
    a.axhline(0, color="#BBBBBB", lw=.7, zorder=0); a.axvline(0, color="#BBBBBB", lw=.7, zorder=0)
    a.set(xlim=(-1.7, 2.8), ylim=(-1.4, 2.05), aspect="equal", xticks=[], yticks=[], xlabel="Move on day 1", ylabel="Move on day 2", title=t); a.text(-.08, 1.04, s, transform=a.transAxes, fontweight="bold", fontsize=10)
fig.tight_layout(); fig.savefig(out / "fig_ball_diamond.png", dpi=400)
