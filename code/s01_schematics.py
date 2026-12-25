"""Schematic figures; all vessels are illustrative, not data."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import FIGURES as OUT
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False})
CLAY, BLUE, GREY = "#B5562B", "#2F5D8A", "#8A8A8A"
mad = lambda a: np.abs(a - a.mean()).mean()

def vessel(ax, a, color, title, cyl=True):
    n = len(a); r = np.sqrt(a); h = 1 / n
    ax.barh((np.arange(n) + .5) / n, 2 * r, height=h, left=-r, color=color, edgecolor="white", linewidth=.3)
    if cyl:
        R = np.sqrt(a.mean()); ax.plot([-R, -R, R, R, -R], [0, 1, 1, 0, 0], "k--", lw=1)
    ax.set(xlim=(-1.6, 1.6), ylim=(-.03, 1.03)); ax.set_title(title); ax.axis("off")

def letter(ax, s): ax.text(0, 1.12, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

n = 40; y = (np.arange(n) + .5) / n
b = np.sin(np.pi * y); b = b - b.mean()
A = 1 + 1.15 * b                       # amphora: wide at mid-height
B = 1 - .75 * b                        # pyxis: pinched at mid-height
w = .4; P = w * A + (1 - w) * B
fig, ax = plt.subplots(1, 3, figsize=(7, 2.6))
for x, a, c, t, l in zip(ax, (A, B, P), (CLAY, BLUE, GREY), ("Amphora", "Pyxis", "40% amphora + 60% pyxis"), "abc"):
    vessel(x, a, c, t); letter(x, l); x.text(.5, -.02, f"MAD = {mad(a):.2f}", transform=x.transAxes, ha="center", va="top")
fig.tight_layout(); fig.savefig(OUT / "fig_mixing.png", dpi=400); print("mix", mad(A), mad(B), mad(P))

q = np.sort(1 + .33 * np.random.default_rng(3).standard_t(5, n) * .8); q = np.clip(q, .15, 2.3)
fig, ax = plt.subplots(1, 4, figsize=(7, 2.6))
vessel(ax[0], q, CLAY, "Each asset,\nre-stacked", False); letter(ax[0], "a")
ax[0].text(.5, -.02, "average asset", transform=ax[0].transAxes, ha="center", va="top")
perm = np.random.default_rng(1).permutation(n)
for x, o, t, l in zip(ax[1:], (q, q[perm], q[::-1]), ("Same\nday order", "Unrelated\nday order", "Opposite\nday order"), "bcd"):
    p = (q + o) / 2; vessel(x, p, GREY, t); letter(x, l); v = mad(p) / mad(q); print(t.replace("\n", " "), v)
    x.text(.5, -.02, f"{v:.0%} of asset MAD", transform=x.transAxes, ha="center", va="top")
fig.tight_layout(); fig.savefig(OUT / "fig_order.png", dpi=400)

m = 400; p = (np.arange(m) + .5) / m
lek = np.where(p < .15, .25 + .75 * (p / .15) ** 1.5, 1.0); lek = lek / lek.mean()
kra = np.where(p > .75, 1 + 1.0 * (np.clip(p - .75, 0, None) / .25) ** 1.5, 1.0); kra = kra / kra.mean()
fig = plt.figure(figsize=(7, 4.1))  # the paper sets museum photographs over the two placeholders; they are not part of this repository
ax = [fig.add_axes(b) for b in ([.025, .075, .2, .42], [.30, .075, .2, .42], [.62, .125, .365, .755])]
for c in (.125, .40): fig.text(c, .76, "(photograph)", ha="center", va="center", color="#B9B3AD", fontsize=8)
vessel(ax[0], lek[::10], BLUE, "Lekythos target"); vessel(ax[1], kra[::10], CLAY, "Krater target")
ax[0].text(.5, -.02, "a few very bad days", transform=ax[0].transAxes, ha="center", va="top")
ax[1].text(.5, -.02, "a few very good days", transform=ax[1].transAxes, ha="center", va="top")
x = np.r_[0, np.arange(1, m + 1) / m]
F = lambda a: np.r_[0, np.cumsum(a) / m]
ax[2].plot([0, 1], [0, 0], "k--", lw=1.2, label="Cylinder")
ax[2].plot(x, F(kra) - x, color=CLAY, lw=2, label="Krater")
ax[2].plot(x, F(lek) - x, color=BLUE, lw=2, ls="-.", label="Lekythos")
ax[2].set(xlabel="Fraction p of days, worst first", ylabel="Fill curve minus cylinder's", xlim=(0, 1), ylim=(-.08, .006))
ax[2].legend(loc="lower center", ncol=3, bbox_to_anchor=(.44, 1.0), handlelength=1.8, columnspacing=1.2)
for c, l in zip((.012, .287, .535), "abc"): fig.text(c, .965, l, fontweight="bold", fontsize=10, va="center")
fig.savefig(OUT / "fig_targets.png", dpi=400)
s = lambda a: (a.mean() - np.median(a)) / np.abs(a - np.median(a)).mean()
print("MAD skew lekythos, krater", s(lek), s(kra), "MAD", mad(lek), mad(kra))
