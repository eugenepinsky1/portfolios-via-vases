"""Shared command line: --data (folder with adj_close.csv) and --out (output folder)."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--data", default=ROOT / "data" / "etf_data", type=Path, help="folder that holds adj_close.csv")
_p.add_argument("--out", default=ROOT / "output", type=Path, help="output folder")
_a, _ = _p.parse_known_args()
PRICES, OUT = _a.data / "adj_close.csv", _a.out
FIGURES, TABLES = OUT / "figures", OUT / "tables"
for _d in (FIGURES, TABLES): _d.mkdir(parents=True, exist_ok=True)
