"""Double vessel: checks of the propositions and the figure (simulated returns, not data)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import FIGURES as OUT
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9})
CLAY, BLUE = "#B5562B", "#2F5D8A"
U = lambda r: np.maximum(r, 0).mean()
L = lambda r: np.maximum(-r, 0).mean()
rng = np.random.default_rng(15)
f = rng.standard_t(5, 60)
R = np.c_[.5 * f + .9 * rng.normal(size=60) + .12, .5 * f + .9 * rng.normal(size=60) + .10]  # percent
w = np.array([.5, .5]); p = R @ w
C = (w @ np.abs(R).mean(0) - np.abs(p).mean()) / 2
u, l = w @ [U(x) for x in R.T], w @ [L(x) for x in R.T]
assert np.isclose(U(p), u - C) and np.isclose(L(p), l - C)
assert np.isclose(U(p) - L(p), p.mean()) and np.isclose((p**2).mean(), (np.maximum(p, 0)**2).mean() + (np.minimum(p, 0)**2).mean())
d = p - p.mean(); assert np.isclose(U(d), L(d)) and np.isclose(2 * U(d), np.abs(d).mean())
cum = np.r_[0, np.cumsum(p)]; mdd = (np.maximum.accumulate(cum) - cum).max()
j = (np.maximum.accumulate(cum) - cum).argmax(); i = cum[:j + 1].argmax()
assert np.isclose(mdd, max(-(p[a:b].sum()) for a in range(60) for b in range(a + 1, 61)))
print("average U, L", u, l, "cancelled", C, "portfolio", U(p), L(p), "Omega", u / l, U(p) / L(p), "MDD", mdd, "days", i, j)

fig, ax = plt.subplots(1, 4, figsize=(7, 3.1))
def double(a, r, title):
    n = len(r); g, b = np.sort(r[r > 0]), np.sort(-r[r <= 0])
    a.barh((np.arange(len(g)) + .5) / n, 2 * g, 1 / n, left=-g, color=BLUE, edgecolor="white", lw=.3)
    a.barh(-(np.arange(len(b)) + .5) / n, 2 * b, 1 / n, left=-b, color=CLAY, edgecolor="white", lw=.3)
    a.axhline(0, color="k", lw=.8); a.set(xlim=(-3.2, 3.2), ylim=(-.66, .74)); a.set_title(title); a.axis("off")
    a.text(.5, -.02, f"gains {U(r):.2f}%\nlosses {L(r):.2f}%", transform=a.transAxes, ha="center", va="top")
double(ax[0], R[:, 0], "Asset 1"); double(ax[1], R[:, 1], "Asset 2"); double(ax[2], p, "50/50 portfolio")
t = np.arange(60); a = ax[3]
a.axhspan(i, j, color="#E6E6E6", lw=0)
a.barh(t + .5, 2 * abs(p), 1, left=-abs(p), color=np.where(p > 0, BLUE, CLAY), edgecolor="white", lw=.3)
a.set(xlim=(-3.2, 3.2), ylim=(-1, 61)); a.set_title("Portfolio, in day order"); a.axis("off")
a.text(.5, -.02, "grey: maximum\ndrawdown", transform=a.transAxes, ha="center", va="top")
for a, s in zip(ax, "abcd"): a.text(0, 1.1, s, transform=a.transAxes, fontweight="bold", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig_double.png", dpi=400)
