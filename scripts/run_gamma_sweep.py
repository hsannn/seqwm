#!/home/sunny5574/miniconda3/envs/agentmark/bin/python
"""
Gamma sweep experiment for E2 Pareto curve.
Runs baseline + multi_channel at each gamma value.
"""

import json
import os
import sys
import copy
import subprocess
from datetime import datetime

GAMMAS = [0.5, 1.0, 1.5, 2.0, 3.0]
BASE_CONFIG = "configs/main_react.json"
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    os.chdir(PROJECT_DIR)

    with open(BASE_CONFIG) as f:
        base = json.load(f)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = os.path.join("output", f"sweep_gamma_{timestamp}")
    os.makedirs(sweep_dir, exist_ok=True)

    results_summary = []

    for gamma in GAMMAS:
        print(f"\n{'='*60}")
        print(f"  GAMMA = {gamma}")
        print(f"{'='*60}\n")

        # Create config for this gamma
        cfg = copy.deepcopy(base)
        cfg["watermark"]["gamma_mc"] = gamma
        cfg["_comment"] = f"Sweep: gamma_mc={gamma}"

        config_path = os.path.join(sweep_dir, f"config_gamma_{gamma}.json")
        with open(config_path, "w") as f:
            json.dump(cfg, f, indent=2)

        # Run experiment
        output_dir = os.path.join(sweep_dir, f"gamma_{gamma}")
        cmd = [
            sys.executable, "run_experiment.py",
            "--config", config_path,
            "--output-dir", output_dir,
            "--modes", "baseline", "multi_channel",
        ]

        print(f"  Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=False)

        if result.returncode != 0:
            print(f"  WARNING: gamma={gamma} exited with code {result.returncode}")
            continue

        # Load summary
        summary_path = os.path.join(output_dir, "summary.json")
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                summary = json.load(f)
            results_summary.append({"gamma": gamma, "summary": summary})
            print(f"  Done. Summary saved.")
        else:
            print(f"  WARNING: no summary.json found")

    # Save combined sweep results
    sweep_summary_path = os.path.join(sweep_dir, "sweep_summary.json")
    with open(sweep_summary_path, "w") as f:
        json.dump(results_summary, f, indent=2)

    # Print Pareto table
    print(f"\n{'='*80}")
    print("GAMMA SWEEP SUMMARY (E2 Pareto)")
    print(f"{'='*80}")
    print(f"{'gamma':<8} {'mode':<15} {'det_mc':<10} {'mc_p':<10} {'mc_z':<8} {'pass_rate':<10}")
    print("-" * 80)
    for entry in results_summary:
        gamma = entry["gamma"]
        for row in entry["summary"]:
            if row.get("round") == "AVG":
                pr = row.get("pass_rate", "-")
                pr_str = f"{pr:.2%}" if isinstance(pr, float) else str(pr)
                det = row.get("det_mc", "-")
                mc_p = row.get("mc_p", "-")
                mc_z = row.get("mc_z", "-")
                mc_p_str = f"{mc_p:.4f}" if isinstance(mc_p, float) else str(mc_p)
                mc_z_str = f"{mc_z:.2f}" if isinstance(mc_z, float) else str(mc_z)
                print(f"{gamma:<8} {row['mode']:<15} {det:<10} {mc_p_str:<10} {mc_z_str:<8} {pr_str:<10}")
    print(f"{'='*80}")
    print(f"\nSweep results: {sweep_summary_path}")


if __name__ == "__main__":
    main()
