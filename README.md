# Portfolios via Vases

Code, result tables and figures for

> E. Pinsky, *Portfolios as Double Vessels: What Diversification Cancels*. Manuscript in preparation for *Risks*.

The paper reads the return record of a portfolio as a pair of vessels. Each gaining day is a slice of the upper vessel, each losing day a slice of the lower one, and the radius of a slice is the size of the move. Mixing assets removes the same amount from the average gain and from the average loss; the paper measures how much is cancelled for nine U.S. sector funds (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY), after calm and after turbulent markets. It compares the Markowitz and minimum-MAD portfolios as the vessels of least volume and of least wall area, compares deviations about the mean and about the median, tests portfolios fitted to a target shape out of sample, and separates the effect of the rebalancing schedule from that of the estimation window.

A companion repository, [returns-via-vases](https://github.com/eugenepinsky1/returns-via-vases), studies single funds and uses the same price files.

## Repository layout

```
code/      download script, analysis scripts s01–s10, paths.py, run_all.py
results/   result tables (CSV, LaTeX rows) and logs/, the printed output of every script
figures/   the paper's figures (PNG)
data/      checksums and summary of the price files used; the prices themselves are not included
```

## Reproducing the results

Requires Python 3.10 or later.

```
pip install -r requirements.txt
python code/download_spy_sector_etfs.py --end 2026-12-23   # daily prices from Yahoo Finance into data/etf_data
python code/run_all.py --quick                             # everything except the window test
python code/run_all.py                                     # everything
```

On two processor cores the quick run takes about three minutes, and the window test (`s08`) about eight more.

Each script can also run on its own; all take `--data` (default `data/etf_data`) and `--out` (default `output`). `s09` reads the table that `s08` writes; the others are independent.

Run on the price files used for the paper, from a clean copy of this repository, scripts `s01` to `s07` and `s10` reproduced their figures and tables exactly (Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2).

The window test (`s08`) repeats exactly on one machine but not from one machine to another. The volatility and MAD portfolios agree to rounding error. The IQR and P95 problems are not convex, and tiny differences in arithmetic can lead the solver to another local optimum. In our second run, growth in the cells of Table 10 changed by at most about 0.03 percentage points, single IQR or P95 portfolios by up to 0.24, and no comparison changed its significance. `results/window_test.csv`, its log and Figure 14 are those of the paper.

A fresh download will differ slightly where Yahoo Finance has revised its adjusted closes; see [`data/README.md`](data/README.md).

| Script | Paper | Writes |
|---|---|---|
| `s01_schematics.py` | Figures 7, 8 and 10 (illustrative) | `fig_mixing.png`, `fig_order.png`, `fig_targets.png` |
| `s02_double_vessel.py` | Section 3, Figure 1 (simulated); numerical checks of the propositions | `fig_double.png` |
| `s03_linear_programs.py` | Sections 5 and 6: the linear programs in full, checked against a grid search | log only |
| `s04_empirical.py` | Tables 5 and 8, Figures 11, 12 and 13, the cancelled shares of Section 8.2 | `sectors.tex`, `targets.tex`, three figures |
| `s05_who_cancels.py` | Tables 7 and 9, cancelled share of the optimized portfolios | log only |
| `s06_clay_glaze.py` | Section 4, Figures 2 to 5 (illustrative), pinched days in the ETF data | four figures |
| `s07_two_centers.py` | Section 4.3, Figure 6 (illustrative), Table 6, the minimum-*H* row of Table 8 | `two_centers.csv`, `fig_two_centers.png` |
| `s08_window_test.py` | Section 8.6, Table 10 | `window_test.csv` |
| `s09_window_figure.py` | Figure 14 | `fig_window.png` |
| `s10_one_curve.py` | Section 5.5, Figure 9, checks of Propositions 13 and 14; Section 8.4 (L-moments, persistence of shape), the cancelled share along the curve in Section 8.2, the minimum-λ₂ row of Table 8 | `one_curve.csv`, `fig_one_curve.png` |

Numbers quoted in the text are in `results/logs/`. Tables 1 to 4 of the paper are descriptive and have no code. In the paper, photographs from The Metropolitan Museum of Art, New York (public domain), stand above the drawings of Figures 2, 3, 7 and 10; they are not included here.

## Choices fixed in the code

- Returns are daily simple returns of adjusted closes (total returns). Descriptive results use 4 January 1999 to 30 December 2025; backtests start on 3 January 2000.
- Portfolios are long-only with at most 25% in one fund, unless stated otherwise, and are estimated on the previous 252 daily returns at the start of each month. Weights drift between rebalancing dates in `s04`, `s05` and `s07`, and are held constant in `s08`.
- Net returns subtract 2 basis points per unit of turnover.
- Turbulent days are those after the most volatile tenth of 21-day periods of SPY.
- Intervals are 95% percentile intervals from 2000 circular block bootstrap samples with blocks of 21 days, with fixed seeds.
- `s08` follows the design of Shah, Malhotra, Salotra and Pinsky (*Risks* 2026, 14, 229) but crosses four windows (21, 63, 126, 252 days) with four schedules. The IQR and P95 problems are not convex, so their solutions may be local.
- MAD is about the mean unless the text says median; the MAD skewness and kurtosis use deviations about the median.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The result tables and figures are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The price data come from Yahoo Finance and are not redistributed here.

## Contact

Eugene Pinsky, Department of Computer Science, Metropolitan College, Boston University — epinsky@bu.edu
