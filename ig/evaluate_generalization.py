"""
Ties the pieces together for the split your locked-in results actually
report: train on some instances, hold out others never seen during
training, evaluate Neural IG+VND on BOTH, and compare against GA on
the held-out set specifically (that's the number that matters for a
generalization claim -- single-instance quality alone doesn't show
transfer).

This wasn't automated before -- it existed as two separate manual CLI
calls (generate_labels.py + ig_vnd.py). This script runs the full
pipeline in one place and reports exactly the comparison your locked-in
approach describes.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import json
import argparse
import time

import numpy as np
import torch

from data.data_generation import CMSProblem
from data.energy_profiles import EnergyProfileManager
from baseline.fitness import evaluate_sequence
from baseline.classical import run_ga
from ig.generate_labels import generate_labels_for_paths
from ig.ranking_dataset import build_job_features
from train_repair_scorer import train as train_repair_scorer
from ig_vnd import load_scorer, run_ig_vnd


def evaluate_all_methods(dataset_path: str, scorer, job_feats, w_ms, w_e, seed: int,
                          neural_n_iterations: int, k: int, vnd_max_rounds: int = 20) -> dict:
    problem = CMSProblem.load(dataset_path)
    energy_mgr = EnergyProfileManager(n_machines=problem.n_machines, seed=0)
    device = next(scorer.parameters()).device

    results = {}

    t0 = time.time()
    ga_result = run_ga(problem.processing_times, energy_mgr, w_ms, w_e, seed=seed)
    results["GA"] = {**ga_result, "seconds": time.time() - t0}

    t0 = time.time()
    neural_result = run_ig_vnd(problem.processing_times, energy_mgr, w_ms, w_e,
                                scorer, job_feats, device,
                                n_iterations=neural_n_iterations, k=k, seed=seed,
                                vnd_max_rounds=vnd_max_rounds)
    results["Neural IG+VND"] = {**neural_result, "seconds": time.time() - t0}

    return results


def main():
    parser = argparse.ArgumentParser(description="Full train/held-out generalization evaluation.")
    parser.add_argument("--train-pattern", type=str, default="data/datasets/pmo81.69_instance*.json")
    parser.add_argument("--held-out-pattern", type=str, default="data/datasets/pmo75.00_instance*.json",
                         help="Must NOT overlap with --train-pattern -- these instances are never "
                              "used for label generation or training.")
    parser.add_argument("--n-destroy-rounds", type=int, default=200)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-neural-iterations", type=int, default=5000,
                         help="Neural IG+VND: cheap forward-pass repair plus bounded VND "
                              "polish per round, needs far more rounds for a budget comparable "
                              "to GA's ~5000 evaluations. Verified directly: a 200-round count "
                              "understated quality by ~9-11%% relative to GA.")
    parser.add_argument("--vnd-max-rounds", type=int, default=20)
    parser.add_argument("--w-makespan", type=float, default=0.5)
    parser.add_argument("--w-energy", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=str, default="config_repair_scorer.yaml")
    parser.add_argument("--labels-path", type=str, default="data/generated/labels.json")
    parser.add_argument("--skip-training", action="store_true",
                         help="Reuse an existing checkpoint instead of regenerating labels + retraining")
    parser.add_argument("--checkpoint", type=str, default="results/repair_scorer.pt")
    args = parser.parse_args()

    train_paths = sorted(glob.glob(args.train_pattern))
    held_out_paths = sorted(glob.glob(args.held_out_pattern))
    overlap = set(train_paths) & set(held_out_paths)
    assert not overlap, f"train and held-out patterns overlap: {overlap}"
    print(f"Train instances ({len(train_paths)}): {train_paths}")
    print(f"Held-out instances ({len(held_out_paths)}): {held_out_paths}")

    if not args.skip_training:
        print("\n--- Generating labels from training instances ---")
        all_triples = generate_labels_for_paths(
            train_paths, args.w_makespan, args.w_energy, args.n_destroy_rounds, args.k, args.seed,
        )
        os.makedirs(os.path.dirname(args.labels_path) or ".", exist_ok=True)
        with open(args.labels_path, "w") as f:
            json.dump({"triples": all_triples}, f)

        print("\n--- Training neural repair scorer ---")
        train_repair_scorer(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = load_scorer(args.checkpoint, device)

    print("\n--- Evaluating on TRAIN instances ---")
    train_results = {}
    for path in train_paths:
        job_feats = build_job_features(CMSProblem.load(path))
        train_results[path] = evaluate_all_methods(
            path, scorer, job_feats, args.w_makespan, args.w_energy,
            args.seed, args.n_neural_iterations, args.k, args.vnd_max_rounds,
        )

    print("\n--- Evaluating on HELD-OUT instances (never seen during training) ---")
    held_out_results = {}
    for path in held_out_paths:
        job_feats = build_job_features(CMSProblem.load(path))
        held_out_results[path] = evaluate_all_methods(
            path, scorer, job_feats, args.w_makespan, args.w_energy,
            args.seed, args.n_neural_iterations, args.k, args.vnd_max_rounds,
        )

    def summarize(results_by_instance, label):
        print(f"\n{label}:")
        print(f"{'Instance':<45} {'Method':<12} {'Scalarized':>12} {'Seconds':>10}")
        print("-" * 82)
        for path, methods in results_by_instance.items():
            for method, r in methods.items():
                print(f"{os.path.basename(path):<45} {method:<12} {r['scalarized']:>12.2f} {r['seconds']:>10.2f}")

    summarize(train_results, "TRAIN instances")
    summarize(held_out_results, "HELD-OUT instances (generalization)")

    # the number that actually matters for a generalization claim:
    # Neural IG+VND vs GA specifically on held-out instances
    print("\n--- Held-out: Neural IG+VND vs GA (the generalization claim) ---")
    n_wins = 0
    for path, methods in held_out_results.items():
        neural_cost = methods["Neural IG+VND"]["scalarized"]
        ga_cost = methods["GA"]["scalarized"]
        won = neural_cost < ga_cost
        n_wins += won
        print(f"  {os.path.basename(path)}: Neural IG+VND={neural_cost:.2f} vs GA={ga_cost:.2f} "
              f"{'(Neural IG+VND wins)' if won else '(GA wins)'}")
    print(f"\nNeural IG+VND beat GA on {n_wins}/{len(held_out_results)} held-out instances")

    output = {"train_results": train_results, "held_out_results": held_out_results}
    os.makedirs("results", exist_ok=True)
    with open("results/generalization_evaluation.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nSaved results/generalization_evaluation.json")


if __name__ == "__main__":
    main()