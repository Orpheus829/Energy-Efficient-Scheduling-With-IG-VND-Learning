"""
Completion-time recursion for flowline-based CMS with missing operations.

Directly implements the modified recursive equation from:
    Sridhar, J. & Rajendran, C. (1996), "Scheduling in flowshop and cellular manufacturing systems with multiple objectives -- a genetic algorithmic approach," Production Planning & Control, 7(4).

Per-cell completion time (eq. 5): for job a appended to partial schedule sigma, at machine j, tracking T = completion time of job a's own last
REAL (non-missing) operation so far:
    if t[a,j] > 0:  q(sigma+a, j) = max(q(sigma, j), T) + t[a, j];  T <- q(sigma+a, j)
    else:           q(sigma+a, j) = q(sigma, j)                    (T unchanged -- job
                                                                      does not visit
                                                                      machine j)

IMPORTANT: makespan and flowtime are NOT simply the max / sum of the last row of the completion matrix. 
As a job may have a missing operation on the very last machine, its "true" finishing time is T --
the completion time of its own last real operation -- not whatever value got
carried into the last column. The CMS-modified aggregates (paper eqs.
6-7) are:
    flowtime  F = sum over jobs of T_job
    makespan  M = max over jobs of T_job
Idle time per machine only accrues before a REAL operation:
    idle_contribution = start_time - previous_release_time
                       = max(prev_release, T) - prev_release
This was verified by hand against the paper's own worked example (sequence {2,3,1,4,5}, stated result MS=110, FT=430) -- see self-test.
"""

import numpy as np


def completion_metrics(processing_times: np.ndarray, sequence: list) -> dict:
    """
    Makespan, total flowtime, total idle time, and per-machine idle time for a fixed job sequence, under the CMS missing-operations recursion.

    processing_times: (n_jobs, n_machines), 0 = missing operation (PMO) sequence: list of job indices, the order jobs are scheduled in
    """
    n_machines = processing_times.shape[1]
    n = len(sequence)

    C = np.zeros((n, n_machines))          # full completion-time matrix (for inspection/plots)
    machine_release = np.zeros(n_machines)  # q(sigma, j) -- running machine release times
    idle_per_machine = np.zeros(n_machines)
    T_per_job = np.zeros(n)                # each job's own last-real-operation completion

    for pos, job in enumerate(sequence):
        T = 0.0
        for m in range(n_machines):
            t = processing_times[job, m]
            prev = machine_release[m]
            if t > 0:
                start = max(prev, T)
                completion = start + t
                idle_per_machine[m] += start - prev
                machine_release[m] = completion
                T = completion
                C[pos, m] = completion
            else:
                C[pos, m] = prev  # carried forward, job does not visit this machine
        T_per_job[pos] = T

    return {
        "sequence": list(sequence),
        "completion_matrix": C,
        "makespan": float(T_per_job.max()),
        "flowtime": float(T_per_job.sum()),
        "idle_time": float(idle_per_machine.sum()),
        "idle_per_machine": idle_per_machine,
        "T_per_job": T_per_job,
    }


class IncrementalScheduler:
    """
    Same recursion, applied one job at a time -- what the Gymnasium env calls in step(). 
    Keeps running machine-release times, idle accumulation, makespan and flowtime so partial-schedule state can be read at every step without recomputing from scratch.
    """

    def __init__(self, processing_times: np.ndarray):
        self.P = processing_times
        self.n_jobs, self.n_machines = processing_times.shape
        self.reset()

    def reset(self):
        self.sequence = []
        self.machine_release = np.zeros(self.n_machines)
        self.idle_per_machine = np.zeros(self.n_machines)
        self.makespan = 0.0
        self.flowtime = 0.0

    def append(self, job: int) -> dict:
        """Schedule `job` next; returns this job's own completion time (T)."""
        T = 0.0
        for m in range(self.n_machines):
            t = self.P[job, m]
            prev = self.machine_release[m]
            if t > 0:
                start = max(prev, T)
                completion = start + t
                self.idle_per_machine[m] += start - prev
                self.machine_release[m] = completion
                T = completion

        self.sequence.append(job)
        self.makespan = max(self.makespan, T)
        self.flowtime += T
        return {
            "job": job,
            "job_completion": T,
            "makespan": self.makespan,
            "flowtime": self.flowtime,
            "idle_per_machine": self.idle_per_machine.copy(),
        }


if __name__ == "__main__":
    # Sridhar & Rajendran (1996) 3x5 reference example, sequence 2:
    # {2,3,1,4,5} (1-indexed) -- their own worked example in the paper,
    # explicitly stated result using "the proposed recursive equation":
    # MAKESPAN = 110, FLOWTIME = 430.
    P = np.array([
        [20,  0, 30],
        [ 0, 10, 30],
        [40, 50,  0],
        [10, 20,  0],
        [10,  0, 10],
    ], dtype=float)
    sequence = [1, 2, 0, 3, 4]  # 0-indexed jobs 2,3,1,4,5

    result = completion_metrics(P, sequence)
    print(f"Makespan:   {result['makespan']} (expected 110)")
    print(f"Flowtime:   {result['flowtime']} (expected 430)")
    print(f"Idle time:  {result['idle_time']}")
    print(f"Idle/machine: {result['idle_per_machine']}")

    assert abs(result["makespan"] - 110) < 1e-6
    assert abs(result["flowtime"] - 430) < 1e-6

    # cross-check: also verify against the paper's cell-by-cell completion
    # matrix, printed explicitly in the paper for this sequence:
    #   row1 [0,10,40]  row2 [40,90,40]  row3 [60,90,90]
    #   row4 [70,110,90]  row5 [80,110,100]
    expected_C = np.array([
        [ 0,  10,  40],
        [40,  90,  40],
        [60,  90,  90],
        [70, 110,  90],
        [80, 110, 100],
    ], dtype=float)
    assert np.allclose(result["completion_matrix"], expected_C), \
        f"completion matrix mismatch:\n{result['completion_matrix']}\nvs expected\n{expected_C}"

    # cross-check: incremental scheduler must match batch computation exactly
    sched = IncrementalScheduler(P)
    for job in sequence:
        sched.append(job)
    assert abs(sched.makespan - result["makespan"]) < 1e-6
    assert abs(sched.flowtime - result["flowtime"]) < 1e-6
    assert np.allclose(sched.idle_per_machine, result["idle_per_machine"])

    print("\n[OK] Matches Sridhar & Rajendran (1996) reference example exactly")
    print("     (makespan, flowtime, AND the full cell-by-cell completion matrix).")
    print("[OK] Incremental computation matches batch computation exactly.")
