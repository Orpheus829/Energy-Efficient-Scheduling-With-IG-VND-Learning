"""
Synthetic CMS scheduling instance generator.

Generates job x machine processing-time matrices with a controllable percentage of missing operations (PMO), matching the experimental design of the domain papers:
  - Sridhar & Rajendran (1996): processing times from a rectangular (uniform) distribution over [1, 99] -- their own stated rationale is that this range produces genuinely difficult instances.
  - Venkataramanaiah (2008): PMO defined as the fraction of zero- processing-time (job, machine) cells; instances swept across PMO in {25%, 50%, 75%, ~82%} 
    at a fixed size (their reference instance, 43 jobs x 16 machines, adapted from Rao & Gu 1995, sits at PMO=81.69%).

This generator produces our OWN synthetic instances at the same scale and PMO levels, rather than trying to source the exact literature matrices (which aren't published in full) 
-- standard, accepted practice per the papers' own methodology (they too generate instances programmatically, not exclusively hand-source them).
"""

import json
import tempfile
import os
import numpy as np


class CMSProblem:
    def __init__(self, processing_times: np.ndarray, name: str = "unnamed"):
        self.processing_times = processing_times
        self.n_jobs, self.n_machines = processing_times.shape
        self.name = name

    @property
    def pmo(self) -> float:
        """Percentage of missing operations -- fraction of zero cells."""
        total = self.n_jobs * self.n_machines
        n_zero = int((self.processing_times == 0).sum())
        return 100.0 * n_zero / total

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({
                "name": self.name,
                "n_jobs": self.n_jobs,
                "n_machines": self.n_machines,
                "processing_times": self.processing_times.tolist(),
            }, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CMSProblem":
        with open(path, "r") as f:
            d = json.load(f)
        return cls(np.array(d["processing_times"], dtype=float), name=d.get("name", "unnamed"))


def generate_instance(
    n_jobs: int,
    n_machines: int,
    target_pmo: float,
    seed: int,
    low: int = 1,
    high: int = 99,
) -> CMSProblem:
    """
    Generate one synthetic instance at a target PMO level.

    Processing times sampled uniform over [low, high] (matching Sridhar & Rajendran's own generation range), then a `target_pmo` fraction of
    cells are zeroed out to create missing operations, matching Venkataramanaiah's PMO sweep methodology.
    """
    rng = np.random.default_rng(seed)
    P = rng.integers(low, high + 1, size=(n_jobs, n_machines)).astype(float)

    n_cells = n_jobs * n_machines
    n_missing = round(n_cells * target_pmo / 100.0)
    zero_idx = rng.choice(n_cells, size=n_missing, replace=False)
    P_flat = P.flatten()
    P_flat[zero_idx] = 0.0
    P = P_flat.reshape(n_jobs, n_machines)

    name = f"synthetic_{n_jobs}x{n_machines}_pmo{target_pmo:.2f}_seed{seed}"
    return CMSProblem(P, name=name)


def generate_pmo_sweep(
    n_jobs: int = 43,
    n_machines: int = 16,
    pmo_levels=(25.0, 50.0, 75.0, 81.69),
    n_instances_per_level: int = 5,
    base_seed: int = 0,
) -> list:
    """Literature-matched PMO sweep: same scale used across the domain papers."""
    instances = []
    for level in pmo_levels:
        for i in range(n_instances_per_level):
            instances.append(
                generate_instance(n_jobs, n_machines, level, seed=base_seed + hash((level, i)) % 100000)
            )
    return instances


if __name__ == "__main__":
    os.makedirs("data/datasets", exist_ok=True)

    pmo_levels = (25.0, 50.0, 75.0, 81.69)
    n_instances_per_level = 5
    base_seed = 0

    for level in pmo_levels:
        for i in range(n_instances_per_level):
            seed = base_seed + i
            problem = generate_instance(
                n_jobs=43,
                n_machines=16,
                target_pmo=level,
                seed=seed,
            )

            path = f"data/datasets/pmo{level:.2f}_instance{i}.json"
            problem.save(path)

            print(
                f"Saved {path} | "
                f"PMO={problem.pmo:.2f}%"
            )

    print("\n[OK] Dataset generation complete.")