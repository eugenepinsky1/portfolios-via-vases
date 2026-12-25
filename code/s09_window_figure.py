"""Figure of the window test. Usage: python code/s09_window_figure.py [--out output]  (needs the window_test.csv of s08)"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import OUT, FIGURES
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False})
t = pd.read_csv(OUT / "window_test.csv"); F = ["Monthly", "Quarterly", "Semi-annual", "Annual"]; WN = [21, 63, 126, 252]
fig, ax = plt.subplots(1, 2, figsize=(7, 2.9))
for a, v, y in zip(ax, ("growth", "ratio"), ("Growth (% a year)", "Growth / volatility")):
    z = t.pivot_table(index="window", columns="schedule", values=v)[F]
    for w, c, m in zip(WN, ("#B5562B", "#D9A27E", "#2F5D8A", "#7D9CBC"), "osD^"): a.plot(range(4), z.loc[w], color=c, marker=m, ms=5, lw=1.4, label=f"{w} days")
    a.plot(range(4), [z.loc[w, f] for w, f in zip(WN, F)], color="k", ls="--", lw=1.6, label="window = holding period", zorder=5)
    a.set(xticks=range(4), xticklabels=F, ylabel=y); a.grid(axis="y", color="#E6E6E6", lw=.6); a.set_axisbelow(True)
for a, s in zip(ax, "ab"): a.text(-.14, 1.04, s, transform=a.transAxes, fontweight="bold", fontsize=10)
h, l = ax[0].get_legend_handles_labels(); fig.tight_layout(rect=(0, .09, 1, 1)); fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7.5)
fig.savefig(FIGURES / "fig_window.png", dpi=400)
