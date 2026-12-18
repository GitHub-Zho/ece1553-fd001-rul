"""Run every window script (tune, freeze, final), optionally several at once, then build the comparison.

    python run_all.py              # one window at a time
    python run_all.py --jobs 2     # two windows in parallel (use as many as you have CPU cores)
    python run_all.py --windows 1 5 30
Finished final runs are skipped, so you can stop and restart safely. Tuning is repeated for a window if you rerun it.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common.settings import RESULTS, WINDOWS  # noqa: E402


def run(W):
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    with (RESULTS / "logs" / f"w{W:02d}.log").open("w") as log:
        code = subprocess.call([sys.executable, str(ROOT / "windows" / f"mlp_w{W:02d}.py"), "all"], stdout=log, stderr=subprocess.STDOUT)
    print(f"window {W}: {'done' if code == 0 else 'FAILED, see results/logs'}", flush=True)
    return code


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--windows", type=int, nargs="*", default=list(WINDOWS))
    a = p.parse_args()
    order = sorted(a.windows, reverse=True)  # biggest windows first so parallel workers finish together
    with ThreadPoolExecutor(a.jobs) as ex:
        codes = list(ex.map(run, order))
    if any(codes):
        raise SystemExit(1)
    subprocess.call([sys.executable, str(ROOT / "compare.py")])
