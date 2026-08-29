"""
Shared normalization scales for the fixed-weight scalarized objective.

Makespan and FEC live on very different raw scales on these instances
(FEC is typically ~10x makespan), so combining them RAW with a nominal
0.5/0.5 weight is NOT actually balanced -- the energy term dominates
regardless of the stated weights. This matters here even more than in
a plain optimization setting: baseline/fitness.py's evaluate_sequence
is what ig/generate_labels.py logs as training labels for the repair
scorer, so an unnormalized objective doesn't just misreport a
metric -- it silently trains the model to prioritize energy far more
than intended.

Both scales are loose, cheap upper bounds -- they only need to bring
each term into a comparable O(1) range before weighting, not be tight.
"""

import numpy as np


def compute_reward_scales(processing_times: np.ndarray, energy_manager) -> tuple:
    """
    Returns (time_scale, energy_scale):
      time_scale   -- loose upper bound on any completion time (sum of
                       all processing times).
      energy_scale -- loose upper bound on total FEC (every machine
                       idle for the full time_scale, at its own power
                       draw).
    Both floored at 1.0 to avoid division by zero on a degenerate
    (all-zero) instance.
    """
    time_scale = max(float(np.asarray(processing_times).sum()), 1.0)
    energy_scale = max(time_scale * float(np.asarray(energy_manager.power).sum()), 1.0)
    return time_scale, energy_scale


if __name__ == "__main__":
    class _FakeMgr:
        def __init__(self, power):
            self.power = np.array(power)

    P = np.array([[20, 0, 30], [0, 10, 30], [40, 50, 0], [10, 20, 0], [10, 0, 10]], dtype=float)
    mgr = _FakeMgr([1.0, 2.0, 3.0])

    ts, es = compute_reward_scales(P, mgr)
    assert abs(ts - P.sum()) < 1e-9
    assert abs(es - P.sum() * 6.0) < 1e-9
    print(f"[OK] time_scale={ts}, energy_scale={es}")

    ts0, es0 = compute_reward_scales(np.zeros((2, 2)), _FakeMgr([1.0, 1.0]))
    assert ts0 == 1.0 and es0 == 2.0
    print("[OK] degenerate all-zero instance floors time_scale at 1.0 (energy_scale follows from it)")
