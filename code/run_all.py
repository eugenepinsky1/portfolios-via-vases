"""Run every analysis of the paper in order, and keep what each script prints in <out>/logs.

Usage (from the repository root):  python code/run_all.py [--data data/etf_data] [--out output] [--quick]
--quick skips s08, the window test, which takes most of the time, and s09, which draws its result.
"""
import subprocess
import sys
import time

from paths import OUT, ROOT

SCRIPTS = ["s01_schematics", "s02_double_vessel", "s03_linear_programs", "s04_empirical", "s05_who_cancels",
           "s06_clay_glaze", "s07_two_centers", "s10_one_curve", "s08_window_test", "s09_window_figure"]

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--quick"]
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    for s in SCRIPTS[:8] if "--quick" in sys.argv else SCRIPTS:
        print(f"\n===== {s}", flush=True); t = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "code" / f"{s}.py"), *args], stdout=subprocess.PIPE, text=True, encoding="utf-8")
        print(r.stdout, end=""); (OUT / "logs" / f"{s}.txt").write_text(r.stdout, encoding="utf-8")
        if r.returncode: sys.exit(f"{s} failed")
        print(f"({time.time() - t:.0f} s)", flush=True)
