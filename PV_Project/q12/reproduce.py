"""Run Wanxiang Route B and the matched weather comparison on Windows, Linux or macOS."""
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXPERT = HERE / "energy-expert"
OUT = HERE / "results"


def main():
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = str(EXPERT)
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "examples/pvod_models_pipeline.py", "dataset/PVOD/station00.csv",
           "--models", "SeasonalNaive", "AutoRidge", "--h", "96", "--step", "96",
           "--season-length", "96", "--num-samples", "3", "--top-k", "2",
           "--plot", "--plot-windows", "1", "--plot-seed", "42", "--output", str(OUT/"q1")]
    print("Running Route B with 96-step forecasts.", flush=True)
    with (OUT/"q1.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=EXPERT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        print((OUT/"q1.log").read_text(encoding="utf-8",errors="replace")[-3000:], file=sys.stderr)
        proc.check_returncode()
    for phase in ("q1", "q2"):
        subprocess.run([sys.executable, "analyze.py", phase], env=env, cwd=HERE, check=True)
    for filename in ("q1_comparison.csv", "q2_scenarios.csv", "q2_nwp_ablation_summary.csv"):
        print(filename)
        print((OUT / filename).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
