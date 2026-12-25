# Data

The price data are not included in this repository: they come from Yahoo Finance, whose terms do not clearly allow redistribution. To get them, run

```
python code/download_spy_sector_etfs.py --end 2026-12-23
```

from the repository root. It writes the daily prices of SPY and the nine sector funds into `data/etf_data/`.

## The files used for the paper

The paper uses prices downloaded through the close of 23 December 2026. On the common calendar of the ten funds, from 22 December 1998 to 23 December 2026, there are 7044 prices and 7043 daily returns per fund, with no missing values. `summary.csv` gives the first and last date and the number of days for each fund.

`SHA256SUMS` holds the checksums of the exact files analysed. To check whether a download matches them:

```
cd data/etf_data
sha256sum -c ../SHA256SUMS
```

The scripts use only `adj_close.csv`, and only days up to 30 December 2025. The files are the same as those of the companion repository, returns-via-vases.

A fresh download will usually not match exactly, because Yahoo Finance recomputes adjusted closes after each dividend and occasionally corrects a price. The scripts then give results that differ slightly from those in `results/`.
