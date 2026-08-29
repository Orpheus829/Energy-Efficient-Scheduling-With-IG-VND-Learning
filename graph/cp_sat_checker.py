"""
CP-SAT ground-truth checker -- an INDEPENDENT verification of graph/recursion.py's completion-time logic, using Google OR-Tools' constraint solver. 
Never appears in the deployed pipeline (ig_vnd.py never imports this) -- purely a validation tool, to confirm the training labels rest on correct completion-time math.

Modeled with CP-SAT's native interval variables, NOT by re-implementing recursion.py's max()/branching logic in constraint form 
-- that would just be the same logic twice, proving nothing independently. 
Instead:
  - One optional interval per (job, machine) REAL operation only (missing operations get no interval at all.
    PMO is respected by simply not creating a variable, not by a conditional constraint)
  - Same-machine intervals: sequenced in the GIVEN job order (no search over orderings -- the sequence is fixed input, 
    this checks "what completion times does this order produce", matching what evaluate_sequence() computes for the same fixed order)
  - same-job intervals: sequenced in machine index order (flowline assumption, matching Sridhar & Rajendran's model)
  - objective: minimize the SUM of all end times, not just makespan -- minimizing only the makespan tail leaves earlier operations free to
    be scheduled later without penalty (any schedule hitting the same optimal tail is "optimal" to CP-SAT); 
    summing forces every operation to its earliest feasible start, matching recursion.py's greedy "as early as possible" semantics. 
If CP-SAT's solved completion times don't match recursion.py's cell-by-cell, that's a real discrepancy worth investigating 
-- not something this file's own logic could hide, since it never touches recursion.py's code path at all.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from ortools.sat.python import cp_model

from graph.recursion import completion_metrics


def cp_sat_completion_times(processing_times: np.ndarray, sequence: list) -> np.ndarray:
    """
    Independently computes the completion-time matrix for a FIXED sequence via CP-SAT interval scheduling. 
    Returns C, shape (len(sequence), n_machines) -- same convention as graph/recursion.py's batch_completion_times: 
    C[pos, m] = that position's completion time on machine m (carried-forward release value where the job has no real operation there).
    """
    n = len(sequence)
    n_machines = processing_times.shape[1]
    horizon = int(processing_times.sum()) + 1

    model = cp_model.CpModel()
    starts, ends, intervals = {}, {}, {}

    for pos, job in enumerate(sequence):
        for m in range(n_machines):
            t = int(processing_times[job, m])
            if t <= 0:
                continue  # missing operation -- no variable created at all
            s = model.NewIntVar(0, horizon, f"start_{pos}_{m}")
            e = model.NewIntVar(0, horizon, f"end_{pos}_{m}")
            iv = model.NewIntervalVar(s, t, e, f"interval_{pos}_{m}")
            starts[pos, m] = s
            ends[pos, m] = e
            intervals[pos, m] = iv

    # same machine: fixed-order, non-overlapping (given sequence order,
    # skipping positions with no real operation there)
    for m in range(n_machines):
        machine_positions = [pos for pos in range(n) if (pos, m) in intervals]
        for a, b in zip(machine_positions, machine_positions[1:]):
            model.Add(ends[a, m] <= starts[b, m])

    # same job: flowline order across the machines it actually visits
    for pos in range(n):
        job_machines = [m for m in range(n_machines) if (pos, m) in intervals]
        for a, b in zip(job_machines, job_machines[1:]):
            model.Add(ends[pos, a] <= starts[pos, b])

    makespan = model.NewIntVar(0, horizon, "makespan")
    if ends:
        model.AddMaxEquality(makespan, list(ends.values()))
    # Minimizing ONLY makespan leaves slack: any schedule hitting the same optimal tail value is "optimal" to CP-SAT, even if earlier operations were pushed later than necessary. 
    # recursion.py's logic is specifically "every operation starts as early as feasible given precedence".
    # Minimizing the SUM of all end times forces exactly that (each operation individually as early as possible), not just the final one.
    if ends:
        model.Minimize(sum(ends.values()))
    else:
        model.Minimize(makespan)

    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), f"CP-SAT solve failed: status={status}"

    C = np.zeros((n, n_machines))
    machine_release = np.zeros(n_machines)
    for pos in range(n):
        for m in range(n_machines):
            if (pos, m) in ends:
                machine_release[m] = solver.Value(ends[pos, m])
            C[pos, m] = machine_release[m]  # carries forward for missing ops, same as recursion.py
    return C


if __name__ == "__main__":
    # the same worked example validated throughout this project: Sridhar & Rajendran (1996), sequence {2,3,1,4,5}
    P = np.array([
        [20,  0, 30], [ 0, 10, 30], [40, 50,  0], [10, 20,  0], [10,  0, 10],
    ], dtype=float)
    sequence = [1, 2, 0, 3, 4]

    cp_sat_C = cp_sat_completion_times(P, sequence)
    recursion_C = completion_metrics(P, sequence)["completion_matrix"]

    print("CP-SAT completion matrix:")
    print(cp_sat_C)
    print("\nrecursion.py completion matrix:")
    print(recursion_C)

    assert np.allclose(cp_sat_C, recursion_C), \
        f"MISMATCH between CP-SAT and recursion.py:\n{cp_sat_C}\nvs\n{recursion_C}"
    print("\n[OK] CP-SAT (independent constraint-programming model) and recursion.py "
          "agree EXACTLY, cell-by-cell")

    # also check against the paper's own stated matrix directly, so this
    # isn't just "CP-SAT agrees with our code" but "CP-SAT agrees with
    # the paper"
    expected_from_paper = np.array([
        [ 0,  10,  40], [40,  90,  40], [60,  90,  90], [70, 110,  90], [80, 110, 100],
    ], dtype=float)
    assert np.allclose(cp_sat_C, expected_from_paper), "CP-SAT disagrees with the paper's own stated matrix"
    print("[OK] CP-SAT also matches Sridhar & Rajendran (1996)'s own stated matrix directly")

    # a real 43x16 instance, sanity-checked against recursion.py (no
    # published reference matrix exists for this one, but independent
    # agreement between two different modeling approaches is itself
    # strong evidence)
    import time
    from data.data_generation import CMSProblem
    problem = CMSProblem.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "datasets", "pmo81.69_instance0.json"))
    rng = np.random.default_rng(0)
    real_sequence = list(rng.permutation(problem.n_jobs))

    t0 = time.time()
    cp_sat_C2 = cp_sat_completion_times(problem.processing_times, real_sequence)
    elapsed = time.time() - t0
    recursion_C2 = completion_metrics(problem.processing_times, real_sequence)["completion_matrix"]
    assert np.allclose(cp_sat_C2, recursion_C2), "mismatch on real 43x16 instance"
    print(f"\n[OK] CP-SAT and recursion.py agree exactly on a real 43-job/16-machine instance "
          f"(CP-SAT solve time: {elapsed:.3f}s)")
