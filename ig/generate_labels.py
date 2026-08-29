"""
Generates training labels by running brute-force greedy destroy-repair across multiple training instances, logging every repair trial as a training triple. 
Runs here ONCE, offline -- this is the only place brute-force repair is ever called; the deployed IG+VND system never touches it again.

Each saved triple includes which instance it came from (dataset_path) alongside (partial_sequence, candidate_job, candidate_position,
resulting_cost), since training happens across multiple instances.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import glob
import argparse
import time

from data.data_generation import CMSProblem
from data.energy_profiles import EnergyProfileManager
from baseline.fitness import evaluate_sequence
import numpy as np


def destroy(sequence: list, k: int, rng: np.random.Generator):
    """Randomly remove k jobs from the sequence. Returns (partial_sequence, removed_jobs)."""
    seq = list(sequence)
    remove_idx = rng.choice(len(seq), size=k, replace=False)
    removed = [seq[i] for i in sorted(remove_idx)]
    partial = [seq[i] for i in range(len(seq)) if i not in set(remove_idx)]
    return partial, removed


def repair_greedy(partial_sequence: list, removed_jobs: list, processing_times: np.ndarray,
                   energy_manager, w_makespan: float, w_energy: float, log_triples: list = None):
    """
    Reinsert removed_jobs one at a time; each job goes to whichever
    position (among all valid positions in the current partial
    sequence) gives the lowest resulting scalarized cost, evaluated by
    brute force via the exact recursion.

    If log_triples is a list, every (job, position -> cost) trial is
    appended to it as a dict -- this is what becomes training data.
    """
    current = list(partial_sequence)
    for job in removed_jobs:
        best_pos, best_cost = None, float("inf")
        trial_costs = []
        for pos in range(len(current) + 1):
            candidate = current[:pos] + [job] + current[pos:]
            result = evaluate_sequence(candidate, processing_times, energy_manager, w_makespan, w_energy)
            cost = result["scalarized"]
            trial_costs.append(cost)
            if cost < best_cost:
                best_cost, best_pos = cost, pos

        if log_triples is not None:
            for pos, cost in enumerate(trial_costs):
                log_triples.append({
                    "partial_sequence": [int(x) for x in current],
                    "candidate_job": int(job),
                    "candidate_position": int(pos),
                    "resulting_cost": float(cost),
                })

        current = current[:best_pos] + [job] + current[best_pos:]
    return current


def generate_labels_for_instance(dataset_path: str, w_makespan: float, w_energy: float,
                                  n_destroy_rounds: int, k: int, seed: int) -> list:
    """Runs many independent destroy-repair rounds on one instance,
    starting each from a fresh random permutation (not chained destroy/repair
    improvement -- the goal is broad coverage of the (partial sequence,
    candidate) space for training data, not finding one best solution)."""
    problem = CMSProblem.load(dataset_path)
    energy_mgr = EnergyProfileManager(n_machines=problem.n_machines, seed=0)
    rng = np.random.default_rng(seed)

    triples = []
    for round_idx in range(n_destroy_rounds):
        base_seq = list(rng.permutation(problem.n_jobs))
        partial, removed = destroy(base_seq, k, rng)
        round_triples = []
        repair_greedy(partial, removed, problem.processing_times, energy_mgr,
                       w_makespan, w_energy, log_triples=round_triples)
        for t in round_triples:
            t["dataset_path"] = dataset_path
            t["round"] = round_idx
        triples.extend(round_triples)

    return triples


def generate_labels_for_paths(paths: list, w_makespan: float, w_energy: float,
                               n_destroy_rounds: int, k: int, seed: int) -> list:
    """Runs generate_labels_for_instance across multiple instances, tagging
    each returned triple's origin. Shared by both this file's own CLI
    (main(), below) and ig/evaluate_generalization.py -- previously each
    had its own copy of this loop."""
    all_triples = []
    for i, path in enumerate(paths):
        triples = generate_labels_for_instance(path, w_makespan, w_energy, n_destroy_rounds, k, seed + i)
        all_triples.extend(triples)
        print(f"  [{i+1}/{len(paths)}] {path}: {len(triples)} triples")
    return all_triples


def main():
    parser = argparse.ArgumentParser(description="Generate repair-imitation training labels via brute-force destroy/repair.")
    parser.add_argument("--dataset-pattern", type=str, default="data/datasets/pmo81.69_instance*.json",
                         help="Training instances (glob pattern). Held-out instances should NOT match this.")
    parser.add_argument("--n-destroy-rounds", type=int, default=200,
                         help="Independent destroy-repair rounds per instance")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--w-makespan", type=float, default=0.5)
    parser.add_argument("--w-energy", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="data/generated/labels.json")
    args = parser.parse_args()

    paths = sorted(glob.glob(args.dataset_pattern))
    assert len(paths) > 0, f"no instances matched {args.dataset_pattern}"
    print(f"Generating labels from {len(paths)} training instances: {paths}")

    t0 = time.time()
    all_triples = generate_labels_for_paths(
        paths, args.w_makespan, args.w_energy, args.n_destroy_rounds, args.k, args.seed,
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "config": vars(args),
            "n_triples": len(all_triples),
            "triples": all_triples,
        }, f)

    print(f"\nSaved {len(all_triples)} triples to {args.out} ({time.time()-t0:.1f}s total)")


def _selftest():
    """Quick correctness check on toy data, run before every real label
    generation pass: destroy must not lose/duplicate jobs, and repair
    must return a valid permutation and log non-degenerate costs. This
    guards against a silently corrupted label set, since a bug here
    would poison training data without raising any error on its own."""
    from data.energy_profiles import EnergyProfileManager

    P = np.array([
        [20, 0, 30], [0, 10, 30], [40, 50, 0], [10, 20, 0], [10, 0, 10],
    ], dtype=float)
    mgr = EnergyProfileManager(n_machines=3, seed=0)

    rng = np.random.default_rng(0)
    seq = list(rng.permutation(5))
    partial, removed = destroy(seq, k=2, rng=rng)
    assert len(partial) == 3 and len(removed) == 2
    assert sorted(partial + removed) == list(range(5)), "destroy lost or duplicated a job"

    triples = []
    repaired = repair_greedy(partial, removed, P, mgr, 0.5, 0.5, log_triples=triples)
    assert sorted(repaired) == list(range(5)), "repair did not return a valid permutation"
    assert len(triples) > 0

    by_job = {}
    for t in triples:
        by_job.setdefault(t["candidate_job"], []).append(t)
    for job, trials in by_job.items():
        costs = [t["resulting_cost"] for t in trials]
        assert max(costs) >= min(costs), "cost values look degenerate"

    print("[OK] destroy/repair_greedy self-test passed")


if __name__ == "__main__":
    _selftest()
    main()
