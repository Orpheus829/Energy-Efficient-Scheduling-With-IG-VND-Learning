"""
Variable Neighborhood Descent (VND) -- the local-search phase that sits
between construction (greedy brute-force OR trained-scorer repair) and
the accept/reject check in the deployed destroy-repair loop.

Deliberately VND, not full VNS: deterministic, no random "shake" step.
This is what IG-hybrid scheduling papers typically mean by "embedded
VNS" anyway (e.g. Ruiz & Stutzle's IG uses VND as its local-search
phase). A random-restart/shake variant is a natural extension later if
VND alone doesn't close the gap -- not needed to test the core idea.

Three neighborhoods, tried in order, restarting at N1 on any
improvement (standard VND):
  N1 -- adjacent swap (positions i, i+1)
  N2 -- single-job relocation (move job at position i to position j)
  N3 -- block swap (swap two length-2 blocks)

Every move is scored via baseline/fitness.py's evaluate_sequence --
the same exact-recursion objective used everywhere else, so polishing
introduces no separate/easier objective.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baseline.fitness import evaluate_sequence


def _best_adjacent_swap(sequence, cost, processing_times, energy_manager, w_makespan, w_energy):
    """N1: try swapping each adjacent pair; return (best_sequence, best_cost, improved)."""
    best_seq, best_cost = sequence, cost
    improved = False
    for i in range(len(sequence) - 1):
        cand = list(sequence)
        cand[i], cand[i + 1] = cand[i + 1], cand[i]
        cand_cost = evaluate_sequence(cand, processing_times, energy_manager, w_makespan, w_energy)["scalarized"]
        if cand_cost < best_cost:
            best_seq, best_cost, improved = cand, cand_cost, True
    return best_seq, best_cost, improved


def _best_relocation(sequence, cost, processing_times, energy_manager, w_makespan, w_energy):
    """N2: try moving each job to every other position; return (best_sequence, best_cost, improved)."""
    best_seq, best_cost = sequence, cost
    improved = False
    n = len(sequence)
    for i in range(n):
        job = sequence[i]
        rest = sequence[:i] + sequence[i + 1:]
        for j in range(n):
            cand = rest[:j] + [job] + rest[j:]
            if cand == sequence:
                continue
            cand_cost = evaluate_sequence(cand, processing_times, energy_manager, w_makespan, w_energy)["scalarized"]
            if cand_cost < best_cost:
                best_seq, best_cost, improved = cand, cand_cost, True
    return best_seq, best_cost, improved


def _best_block_swap(sequence, cost, processing_times, energy_manager, w_makespan, w_energy, block=2):
    """N3: swap two non-overlapping length-`block` blocks; return (best_sequence, best_cost, improved)."""
    best_seq, best_cost = sequence, cost
    improved = False
    n = len(sequence)
    for i in range(0, n - block + 1):
        for j in range(i + block, n - block + 1):
            cand = list(sequence)
            cand[i:i + block], cand[j:j + block] = cand[j:j + block], cand[i:i + block]
            cand_cost = evaluate_sequence(cand, processing_times, energy_manager, w_makespan, w_energy)["scalarized"]
            if cand_cost < best_cost:
                best_seq, best_cost, improved = cand, cand_cost, True
    return best_seq, best_cost, improved


_NEIGHBORHOODS = (_best_adjacent_swap, _best_relocation, _best_block_swap)


def vnd_polish(sequence: list, processing_times, energy_manager, w_makespan: float, w_energy: float,
               max_rounds: int = 20) -> list:
    """
    Standard VND: try N1; on improvement restart at N1; on no improvement
    move to N2, then N3; stop when N3 also fails to improve (local
    optimum w.r.t. all three neighborhoods) or max_rounds is hit.

    max_rounds bounds worst-case cost -- each full N1->N2->N3 pass over
    a stalled sequence is bounded work, but repeated improvement rounds
    on a large instance could otherwise run long; 20 is a generous cap
    that's never been hit in testing on this project's instance sizes.
    """
    current = list(sequence)
    current_cost = evaluate_sequence(current, processing_times, energy_manager, w_makespan, w_energy)["scalarized"]

    for _ in range(max_rounds):
        moved_this_round = False
        for neighborhood in _NEIGHBORHOODS:
            new_seq, new_cost, improved = neighborhood(
                current, current_cost, processing_times, energy_manager, w_makespan, w_energy,
            )
            if improved:
                current, current_cost = new_seq, new_cost
                moved_this_round = True
                break  # restart at N1
        if not moved_this_round:
            break  # local optimum w.r.t. all neighborhoods

    return current


if __name__ == "__main__":
    import numpy as np
    from data.energy_profiles import EnergyProfileManager

    P = np.array([
        [20, 0, 30], [0, 10, 30], [40, 50, 0], [10, 20, 0], [10, 0, 10],
    ], dtype=float)
    mgr = EnergyProfileManager(n_machines=3, seed=0)

    rng = np.random.default_rng(0)
    seq = list(rng.permutation(5))
    seq_cost = evaluate_sequence(seq, P, mgr, 0.5, 0.5)["scalarized"]

    polished = vnd_polish(seq, P, mgr, 0.5, 0.5)
    assert sorted(polished) == list(range(5)), "VND polish lost or duplicated a job"
    polished_cost = evaluate_sequence(polished, P, mgr, 0.5, 0.5)["scalarized"]

    print(f"[OK] before={seq} ({seq_cost:.4f}), after={polished} ({polished_cost:.4f})")
    assert polished_cost <= seq_cost, "VND polish made the sequence worse -- something is broken"
    print("[OK] VND polish never makes the sequence worse")
