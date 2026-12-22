"""Reproduce the main comparisons, then the optional sensitivity checks.
Run python analysis/reproduce.py --all for every experiment.
"""
import argparse
from pathlib import Path
import os
import sys
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all",action="store_true",help="Include the supporting studies")
    parser.add_argument("--jobs",type=int,default=2,help="Workers for the main time splits")
    args=parser.parse_args()
    tasks=[["evaluate.py", "--jobs", str(args.jobs)]]
    if args.all:
        tasks.extend([[file+".py"] for file in ("development","conversion","events","power_jump",
                                                "tail","precision","forward","drivers")])
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", NUMEXPR_NUM_THREADS="1",
             MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    results=HERE/"results"
    results.mkdir(exist_ok=True)
    for task in tasks:
        name=Path(task[0]).stem
        print("Running",name,flush=True)
        target=results/(name+".log")
        with target.open("w",encoding="utf-8") as log:
            proc=subprocess.run([sys.executable,*task],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            print(target.read_text(encoding="utf-8",errors="replace")[-2500:],file=sys.stderr)
            proc.check_returncode()
    import pandas as pd
    s=pd.read_csv(results/"summary.csv")
    print(s.iloc[:5,:10].round(4).to_string(index=False))
    print("Outputs:",results)


if __name__ == "__main__":
    main()

