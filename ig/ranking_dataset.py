"""
Turns ig/generate_labels.py's logged triples into ranking-loss training groups.

A "group" = all trials sharing the same (dataset_path, round,
candidate_job, partial_sequence) -- i.e. one repair-step's worth of
"where should this job go" candidates. The target is the position with
the LOWEST resulting_cost among the group (ties broken by first
occurrence). This directly matches the hit-rate metric: hit = does
argmax(predicted_scores) equal this target index.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from data.data_generation import CMSProblem


def build_job_features(problem: CMSProblem) -> np.ndarray:
    """(n_jobs, n_machines + 2): normalized per-machine processing times,
    normalized total work, normalized number of real operations."""
    P = problem.processing_times
    scale = max(P.max(), 1.0)
    work_scale = max(P.sum(axis=1).max(), 1.0)

    feats = np.zeros((problem.n_jobs, problem.n_machines + 2), dtype=np.float32)
    feats[:, :problem.n_machines] = P / scale
    feats[:, problem.n_machines] = P.sum(axis=1) / work_scale
    feats[:, problem.n_machines + 1] = (P > 0).sum(axis=1) / max(problem.n_machines, 1)
    return feats


def group_triples(triples: list) -> list:
    """Returns a list of groups: {dataset_path, candidate_job, partial_sequence, target_position}."""
    buckets = {}
    for t in triples:
        key = (t["dataset_path"], t["round"], t["candidate_job"], tuple(t["partial_sequence"]))
        buckets.setdefault(key, []).append(t)

    groups = []
    for key, trials in buckets.items():
        dataset_path, _round, candidate_job, partial_sequence = key
        best = min(trials, key=lambda t: t["resulting_cost"])
        groups.append({
            "dataset_path": dataset_path,
            "candidate_job": candidate_job,
            "partial_sequence": list(partial_sequence),
            "target_position": best["candidate_position"],
            "n_candidates": len(trials),
        })
    return groups


if __name__ == "__main__":
    # small synthetic check: build a group manually and confirm the target
    # matches the actual minimum-cost trial
    triples = [
        {"dataset_path": "x.json", "round": 0, "candidate_job": 7,
         "partial_sequence": [1, 2, 3], "candidate_position": 0, "resulting_cost": 50.0},
        {"dataset_path": "x.json", "round": 0, "candidate_job": 7,
         "partial_sequence": [1, 2, 3], "candidate_position": 1, "resulting_cost": 30.0},
        {"dataset_path": "x.json", "round": 0, "candidate_job": 7,
         "partial_sequence": [1, 2, 3], "candidate_position": 2, "resulting_cost": 40.0},
        # a second, unrelated group (different candidate_job) shouldn't mix in
        {"dataset_path": "x.json", "round": 0, "candidate_job": 9,
         "partial_sequence": [1, 2, 3], "candidate_position": 0, "resulting_cost": 10.0},
    ]
    groups = group_triples(triples)
    assert len(groups) == 2, f"expected 2 groups, got {len(groups)}"

    g7 = next(g for g in groups if g["candidate_job"] == 7)
    assert g7["target_position"] == 1, f"expected target_position=1 (cost 30.0 is lowest), got {g7['target_position']}"
    assert g7["n_candidates"] == 3
    print(f"[OK] group for job 7: target_position={g7['target_position']} "
          f"(correctly picked lowest-cost trial), n_candidates={g7['n_candidates']}")

    g9 = next(g for g in groups if g["candidate_job"] == 9)
    assert g9["n_candidates"] == 1
    print(f"[OK] group for job 9 correctly separated (didn't merge with job 7's group)")
