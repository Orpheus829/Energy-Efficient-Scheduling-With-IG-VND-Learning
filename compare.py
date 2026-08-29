"""
Compares Neural IG + VND against GA, SA, and NSGA-II -- all four methods run LIVE within this script, across n_seeds each. 
No PPO, no offline pre-computed result files needed: every method here is fast enough to run directly 
(this is a simplification over the old PPO-based approach, which had to read pre-trained results from disk since PPO training itself was too slow to run inline).

Neural IG+VND specifically needs a trained checkpoint (train_repair_scorer.py's output) -- if none is available (e.g. torch isn't set up yet, or training hasn't been run), 
this script still runs and reports the other three methods, with a clear note that it was skipped, rather than failing outright.

Every method is scored through baseline/fitness.py's evaluate_sequence() -- the same exact-recursion objective for all four, so the comparison is apples-to-apples by construction.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import csv

import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu

from data.data_generation import CMSProblem
from data.energy_profiles import EnergyProfileManager
from baseline.classical import run_ga, run_sa, run_nsga2
from ig.ranking_dataset import build_job_features


def try_load_neural_ig_vnd(checkpoint_path: str):
    """Returns (scorer, device) or (None, None) if unavailable -- torch missing, or no checkpoint trained yet. Never raises."""
    try:
        import torch
        from ig_vnd import load_scorer
    except ImportError as e:
        print(f"[Neural IG+VND skipped] torch/ig_vnd not available: {e}")
        return None, None

    if not os.path.exists(checkpoint_path):
        print(f"[Neural IG+VND skipped] no checkpoint found at {checkpoint_path} "
              f"-- run train_repair_scorer.py first")
        return None, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = load_scorer(checkpoint_path, device)
    return scorer, device


def run_baseline_multiseed(run_fn, n_seeds: int, **kwargs) -> list:
    return [run_fn(seed=s, **kwargs) for s in range(n_seeds)]


def run_neural_ig_vnd_multiseed(scorer, device, job_feats, n_seeds: int, **kwargs) -> list:
    from ig_vnd import run_ig_vnd
    return [run_ig_vnd(scorer=scorer, device=device, job_feats=job_feats, seed=s, **kwargs)
            for s in range(n_seeds)]


def significance_tests(target_values: np.ndarray, baseline_values: np.ndarray) -> dict:
    """
    Wilcoxon (paired, same seed index) and Mann-Whitney (unpaired) --reported together since they answer different questions.
    """
    n = min(len(target_values), len(baseline_values))
    if n < 2:
        return {"wilcoxon_p": None, "mannwhitney_p": None, "note": "fewer than 2 paired samples"}

    out = {}
    diffs = target_values[:n] - baseline_values[:n]
    if np.all(diffs == 0):
        out["wilcoxon_p"] = 1.0
    else:
        try:
            _, p = wilcoxon(target_values[:n], baseline_values[:n])
            out["wilcoxon_p"] = float(p)
        except ValueError as e:
            out["wilcoxon_p"] = None
            out["wilcoxon_note"] = str(e)

    try:
        _, p = mannwhitneyu(target_values, baseline_values, alternative="two-sided")
        out["mannwhitney_p"] = float(p)
    except ValueError as e:
        out["mannwhitney_p"] = None
        out["mannwhitney_note"] = str(e)

    return out


def summarize(name: str, results: list) -> dict:
    makespans = np.array([r["makespan"] for r in results], dtype=float)
    fecs = np.array([r["fec"] for r in results], dtype=float)
    scalarized = np.array([r["scalarized"] for r in results], dtype=float)
    return {
        "method": name, "n": len(results),
        "makespan_mean": float(makespans.mean()), "makespan_std": float(makespans.std()),
        "fec_mean": float(fecs.mean()), "fec_std": float(fecs.std()),
        "scalarized_mean": float(scalarized.mean()), "scalarized_std": float(scalarized.std()),
        "makespan_values": makespans.tolist(), "fec_values": fecs.tolist(),
        "scalarized_values": scalarized.tolist(),
    }


def run_comparison(dataset_path: str, w_makespan: float, w_energy: float, n_seeds: int,
                    baselines: list, ga_kwargs: dict, sa_kwargs: dict, nsga2_kwargs: dict,
                    neural_ig_vnd_kwargs: dict, neural_checkpoint: str) -> dict:
    problem = CMSProblem.load(dataset_path)
    energy_mgr = EnergyProfileManager(n_machines=problem.n_machines, seed=0)

    runners = {"GA": (run_ga, ga_kwargs), "SA": (run_sa, sa_kwargs), "NSGA-II": (run_nsga2, nsga2_kwargs)}
    summaries = {}
    for name in baselines:
        run_fn, kwargs = runners[name]
        results = run_baseline_multiseed(
            run_fn, n_seeds, processing_times=problem.processing_times, energy_manager=energy_mgr,
            w_makespan=w_makespan, w_energy=w_energy, **kwargs,
        )
        summaries[name] = summarize(name, results)

    scorer, device = try_load_neural_ig_vnd(neural_checkpoint)
    if scorer is not None:
        job_feats = build_job_features(problem)
        neural_results = run_neural_ig_vnd_multiseed(
            scorer, device, job_feats, n_seeds,
            processing_times=problem.processing_times, energy_manager=energy_mgr,
            w_makespan=w_makespan, w_energy=w_energy, **neural_ig_vnd_kwargs,
        )
        summaries["Neural IG+VND"] = summarize("Neural IG+VND", neural_results)
    else:
        summaries["Neural IG+VND"] = None

    tests = {}
    if summaries["Neural IG+VND"] is not None:
        target_scalar = np.array(summaries["Neural IG+VND"]["scalarized_values"])
        for name in baselines:
            base_scalar = np.array(summaries[name]["scalarized_values"])
            tests[f"NeuralIGVND_vs_{name}"] = significance_tests(target_scalar, base_scalar)

    return {"summaries": summaries, "significance_tests": tests,
            "instance": {"dataset_path": dataset_path, "n_jobs": problem.n_jobs,
                          "n_machines": problem.n_machines, "pmo": problem.pmo}}


def print_summary_table(summaries: dict):
    print(f"\n{'Method':<12} {'n':>3}  {'Makespan (mean±std)':>22}  {'FEC (mean±std)':>18}  "
          f"{'Scalarized (mean±std)':>22}  {'seconds (mean)':>14}")
    print("-" * 98)
    for name, s in summaries.items():
        if s is None:
            print(f"{name:<12} {'--':>3}  {'(no checkpoint -- skipped)':>22}")
            continue
        print(f"{name:<12} {s['n']:>3}  "
              f"{s['makespan_mean']:>10.2f} ± {s['makespan_std']:<8.2f}  "
              f"{s['fec_mean']:>7.3f} ± {s['fec_std']:<7.3f}  "
              f"{s['scalarized_mean']:>10.3f} ± {s['scalarized_std']:<8.3f}")


def print_significance_table(tests: dict):
    if not tests:
        print("\n(No significance tests -- Neural IG+VND checkpoint unavailable)")
        return
    print(f"\n{'Comparison':<24} {'Wilcoxon p':>12}  {'Mann-Whitney p':>16}")
    print("-" * 56)
    for name, t in tests.items():
        wp = f"{t['wilcoxon_p']:.4f}" if t.get("wilcoxon_p") is not None else "n/a"
        mp = f"{t['mannwhitney_p']:.4f}" if t.get("mannwhitney_p") is not None else "n/a"
        print(f"{name:<24} {wp:>12}  {mp:>16}")


def save_csv(summaries: dict, path: str):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "n", "makespan_mean", "makespan_std",
                          "fec_mean", "fec_std", "scalarized_mean", "scalarized_std"])
        for name, s in summaries.items():
            if s is None:
                continue
            writer.writerow([name, s["n"], s["makespan_mean"], s["makespan_std"],
                              s["fec_mean"], s["fec_std"], s["scalarized_mean"], s["scalarized_std"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Neural IG+VND vs GA/SA/NSGA-II.")
    parser.add_argument("--pmo", type=float, default=81.69)
    parser.add_argument("--instance", type=int, default=0)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--w-makespan", type=float, default=0.5)
    parser.add_argument("--w-energy", type=float, default=0.5)
    parser.add_argument("--neural-checkpoint", type=str, default="results/repair_scorer.pt")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--neural-iterations", type=int, default=5000,
                         help="see README for why this differs from GA/SA's budgets")
    parser.add_argument("--vnd-max-rounds", type=int, default=20)
    parser.add_argument("--baselines", type=str, nargs="+", default=["GA"], choices=["GA", "SA", "NSGA-II"],
                         help="GA is mandatory; SA/NSGA-II are opt-in (see README)")
    args = parser.parse_args()

    dataset_path = f"data/datasets/pmo{args.pmo:.2f}_instance{args.instance}.json"

    result = run_comparison(
        dataset_path, args.w_makespan, args.w_energy, args.n_seeds, args.baselines,
        ga_kwargs={"pop_size": 50, "n_gen": 100},
        sa_kwargs={"n_iterations": 2000},
        nsga2_kwargs={"pop_size": 50, "n_gen": 100},
        neural_ig_vnd_kwargs={"n_iterations": args.neural_iterations, "k": args.k,
                               "vnd_max_rounds": args.vnd_max_rounds},
        neural_checkpoint=args.neural_checkpoint,
    )

    print_summary_table(result["summaries"])
    print_significance_table(result["significance_tests"])

    os.makedirs("results", exist_ok=True)
    tag = f"pmo{args.pmo}_instance{args.instance}_seeds{args.n_seeds}"

    json_path = f"results/comparison_{tag}.json"
    csv_path = f"results/comparison_summary_{tag}.csv"

    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    save_csv(result["summaries"], csv_path)

    print(f"\nSaved {json_path} and {csv_path}")