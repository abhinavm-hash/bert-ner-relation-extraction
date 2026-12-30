"""Runs the project stage by stage and remembers what is already done.

python run.py             # baseline -> report
python run.py --bert      # baseline -> BERT -> report (needs a GPU)
python run.py --force     # start again
"""
import argparse
import json
import subprocess
import sys

from nerre import ROOT

STATE = ROOT / "results" / "state.json"
STAGES = {
    "baseline": [sys.executable, "-m", "nerre.baseline"],
    "bert": [sys.executable, "-m", "nerre.bert"],
    "report": [sys.executable, "scripts/build_report.py"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    STATE.parent.mkdir(exist_ok=True)
    done = [] if args.force or not STATE.exists() else json.loads(STATE.read_text())

    for name, cmd in STAGES.items():
        if name == "bert" and not args.bert:
            continue
        if name in done and name != "report":
            print(f"[skip] {name} already done")
            continue
        print(f"[run] {name}")
        subprocess.run(cmd, check=True, cwd=ROOT)
        if name not in done:
            done.append(name)
            STATE.write_text(json.dumps(done))


if __name__ == "__main__":
    main()
