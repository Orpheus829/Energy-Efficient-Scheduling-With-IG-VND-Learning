"""
Shared fitness function for all methods: the three OR baselines (GA, SA, NSGA-II), the brute-force destroy/repair label generator (ig/generate_labels.py), 
and the deployed IG+VND's VND polish and accept/reject check. Everyone scores a candidate sequence using the SAME recursion (graph/recursion.py) and SAME energy model (data/energy_profiles.py), 
so every method is evaluated on an identical, already-validated objective -- nobody gets a different or easier-to-optimize scoring function.

The scalarized objective normalizes makespan and FEC by instance-derived scales (scoring.py) before applying w_makespan/w_energy --
(generate_labels.py's logged repair decisions become the repair scorer's training labels, so an unnormalized objective would silently teach the model the wrong priorities).
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from graph.recursion import completion_metrics
from scoring import compute_reward_scales


def evaluate_sequence(sequence, processing_times: np.ndarray, energy_manager,
                       w_makespan: float = 0.5, w_energy: float = 0.5) -> dict:
    """
    sequence: list/array of job indices (a permutation of range(n_jobs))
    returns: dict with makespan, fec (both RAW, for interpretability/reporting) and "scalarized" 
            -- the NORMALIZED fixed-weight objective (lower is better -- this is what every method
             in this project minimizes, and what the repair scorer's training labels are derived from).
    """
    metrics = completion_metrics(processing_times, list(sequence))
    fec = energy_manager.fec_from_idle_vector(metrics["idle_per_machine"])
    time_scale, energy_scale = compute_reward_scales(processing_times, energy_manager)
    scalarized = w_makespan * (metrics["makespan"] / time_scale) + w_energy * (fec / energy_scale)
    return {
        "sequence": [int(j) for j in sequence],  # plain int, not numpy int64 -- JSON-serializable
        "makespan": metrics["makespan"],
        "flowtime": metrics["flowtime"],
        "idle_time": metrics["idle_time"],
        "fec": fec,
        "scalarized": scalarized,
    }


if __name__ == "__main__":
    from data.energy_profiles import EnergyProfileManager

    P = np.array([
        [20,  0, 30],
        [ 0, 10, 30],
        [40, 50,  0],
        [10, 20,  0],
        [10,  0, 10],
    ], dtype=float)
    mgr = EnergyProfileManager(n_machines=3, seed=0)

    # same sequence validated in recursion.py: MS=110, FT=430
    result = evaluate_sequence([1, 2, 0, 3, 4], P, mgr, w_makespan=0.5, w_energy=0.5)
    assert abs(result["makespan"] - 110) < 1e-6
    assert abs(result["flowtime"] - 430) < 1e-6
    ts, es = compute_reward_scales(P, mgr)
    expected_scalarized = 0.5 * (result["makespan"] / ts) + 0.5 * (result["fec"] / es)
    assert abs(result["scalarized"] - expected_scalarized) < 1e-9
    print(f"[OK] evaluate_sequence matches recursion.py exactly: "
          f"makespan={result['makespan']}, fec={result['fec']:.4f}, "
          f"scalarized (normalized)={result['scalarized']:.4f}")
