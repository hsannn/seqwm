#!/home/sunny5574/miniconda3/envs/agentmark/bin/python
"""
Partial gamma sweep: runs a subset of gamma values.
Usage: python run_gamma_sweep_partial.py --gammas 0.5 1.0 --output-dir output/sweep_xxx
"""

import argparse
import json
import os
import sys
import copy
import subprocess

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_CONFIG = os.path.join(PROJECT_DIR, "configs/sweep_react.json")
PYTHON = sys.executable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gammas", nargs="+", type=float, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    os.chdir(PROJECT_DIR)

    with open(BASE_CONFIG) as f:
        base = json.load(f)

    os.makedirs(args.output_dir, exist_ok=True)

    for gamma in args.gammas:
        print(f"\n{'='*60}", flush=True)
        print(f"  GAMMA = {gamma}", flush=True)
        print(f"{'='*60}\n", flush=True)

        cfg = copy.deepcopy(base)
        cfg["watermark"]["gamma_mc"] = gamma

        config_path = os.path.join(args.output_dir, f"config_gamma_{gamma}.json")
        with open(config_path, "w") as f:
            json.dump(cfg, f, indent=2)

        output_dir = os.path.join(args.output_dir, f"gamma_{gamma}")

        cmd = [
            PYTHON, "run_experiment.py",
            "--config", config_path,
            "--output-dir", output_dir,
            "--modes", "baseline", "multi_channel",
        ]

        print(f"  Running: {' '.join(cmd)}", flush=True)
        result = subprocess.run(cmd)

        if result.returncode != 0:
            print(f"  WARNING: gamma={gamma} exited with code {result.returncode}", flush=True)
        else:
            print(f"  Done: gamma={gamma}", flush=True)

    print(f"\nAll gammas complete: {args.gammas}", flush=True)


if __name__ == "__main__":
    main()
