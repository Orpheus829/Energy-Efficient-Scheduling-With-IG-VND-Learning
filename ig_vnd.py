"""
Deployed IG + VND + Learning: destroy + repair-via-trained-scorer + VND polish + accept-if-not-worse.

This replaces the earlier, pre-VND deployed script. The destroy/repair/accept skeleton
is Iterated Greedy; what that earlier version was missing was a local-search
phase between construction and acceptance, which is why a locally
decent repair scorer (55-64% hit rate) could still lose to GA in the
full loop -- one bad placement early in a greedy, no-lookahead repair
had no way to get fixed. VND closes that gap.

Repair still uses one batched forward pass of the trained RepairScorer
-- no brute-force position evaluation, no calls to GA/SA/NSGA-II.
VND then runs a bounded local search on the repaired candidate,
scored via the same exact-recursion evaluate_sequence() used
everywhere else, before the accept/reject check.

Label-generation code lives in ig/generate_labels.py; this file
never imports or calls it.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import time

import numpy as np
import torch

from data.data_generation import CMSProblem
from data.energy_profiles import EnergyProfileManager
from baseline.fitness import evaluate_sequence
from ig.ranking_dataset import build_job_features
from ig.generate_labels import destroy
from ig.vnd_polish import vnd_polish
from model.repair_scorer import RepairScorer


def load_scorer(checkpoint_path: str, device) -> RepairScorer:
    ckpt = torch.load(checkpoint_path, map_location=device)
    scorer = RepairScorer(
        ckpt["job_feat_dim"], hidden_dim=ckpt["hidden_dim"], num_heads=ckpt["num_heads"],
        num_layers=ckpt["num_layers"], max_seq_len=ckpt["max_seq_len"], mlp_dim=ckpt["mlp_dim"],
    ).to(device)
    scorer.load_state_dict(ckpt["state_dict"])
    scorer.eval()
    return scorer


def repair_with_scorer(partial_sequence: list, removed_jobs: list, job_feats: np.ndarray,
                        scorer: RepairScorer, device) -> list:
    """Greedy one-job-at-a-time repair; each job's insertion position
    comes from ONE scorer forward pass (argmax), not brute-force
    evaluate_sequence calls. VND polish (applied afterward, in
    run_ig_vnd) is what corrects mistakes this greedy step makes."""
    current = list(partial_sequence)
    with torch.no_grad():
        for job in removed_jobs:
            L = len(current)
            partial_t = torch.tensor(
                np.stack([job_feats[j] for j in current]), dtype=torch.float32, device=device
            ).unsqueeze(0)
            seq_len_t = torch.tensor([L], device=device)
            candidate_t = torch.tensor(job_feats[job], dtype=torch.float32, device=device).unsqueeze(0)

            scores = scorer(partial_t, seq_len_t, candidate_t)  # (1, L+1)
            best_pos = int(scores[0, :L + 1].argmax().item())
            current = current[:best_pos] + [job] + current[best_pos:]
    return current


def run_ig_vnd(processing_times: np.ndarray, energy_manager, w_makespan: float, w_energy: float,
               scorer: RepairScorer, job_feats: np.ndarray, device,
               n_iterations: int = 200, k: int = 4, seed: int = 0,
               vnd_max_rounds: int = 20) -> dict:
    n_jobs = processing_times.shape[0]
    rng = np.random.default_rng(seed)

    current = list(rng.permutation(n_jobs))
    current_result = evaluate_sequence(current, processing_times, energy_manager, w_makespan, w_energy)
    best, best_cost = list(current), current_result["scalarized"]

    for _ in range(n_iterations):
        partial, removed = destroy(current, k, rng)
        candidate = repair_with_scorer(partial, removed, job_feats, scorer, device)
        candidate = vnd_polish(candidate, processing_times, energy_manager, w_makespan, w_energy,
                                max_rounds=vnd_max_rounds)
        candidate_result = evaluate_sequence(candidate, processing_times, energy_manager, w_makespan, w_energy)

        if candidate_result["scalarized"] <= current_result["scalarized"]:
            current, current_result = candidate, candidate_result
            if current_result["scalarized"] < best_cost:
                best, best_cost = list(current), current_result["scalarized"]

    return evaluate_sequence(best, processing_times, energy_manager, w_makespan, w_energy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run deployed IG+VND+Learning on one instance.")
    parser.add_argument("--dataset", type=str, default="data/datasets/pmo81.69_instance0.json")
    parser.add_argument("--checkpoint", type=str, default="results/repair_scorer.pt")
    parser.add_argument("--w-makespan", type=float, default=0.5)
    parser.add_argument("--w-energy", type=float, default=0.5)
    parser.add_argument("--n-iterations", type=int, default=200)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vnd-max-rounds", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    problem = CMSProblem.load(args.dataset)
    energy_mgr = EnergyProfileManager(n_machines=problem.n_machines, seed=0)
    job_feats = build_job_features(problem)

    scorer = load_scorer(args.checkpoint, device)

    t0 = time.time()
    result = run_ig_vnd(
        problem.processing_times, energy_mgr, args.w_makespan, args.w_energy,
        scorer, job_feats, device, n_iterations=args.n_iterations, k=args.k, seed=args.seed,
        vnd_max_rounds=args.vnd_max_rounds,
    )
    elapsed = time.time() - t0

    print(f"IG+VND result: makespan={result['makespan']:.2f}, fec={result['fec']:.4f}, "
          f"scalarized={result['scalarized']:.4f}, {elapsed:.2f}s")
