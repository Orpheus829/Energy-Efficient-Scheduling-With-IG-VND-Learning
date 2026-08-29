"""
Fixed Energy Consumption (FEC) model.

Per Saddikuti & Pesaru (2019), "NSGA Based Algorithm for Energy Efficient Scheduling in Cellular Manufacturing," Procedia Manufacturing:

    E_F = sum_j sum_i  P_j^F * T(pi_i, j)

where P_j^F : Machine j's fixed (standby) power draw 
      T(pi_i,j) : The idle/standby time of machine j while processing sequence pi. 
The paper states its own per-machine power values were adopted from Li, Lu & Zhou (2016),
 "Multi-objective energy saving scheduling for a permutation flow line," Journal of Engineering Manufacturing.

This is deliberately an IDLE-TIME-ONLY energy model, matching the actual FEC formula used in the paper. 
Keeping it this way means our NSGA-II baseline comparison (when picked back up) is a fair, apples-to-apples comparison 
against the same objective the paper's own NSGA-II was tuned against, rather than a different, harder-to-compare energy definition.
"""

import json
import numpy as np
import os
import tempfile


class EnergyProfileManager:
    def __init__(self, n_machines: int, power_range=(0.5, 5.0), seed: int = 0):
        """
        Per-machine fixed (standby) power values, P_j^F.

        Sampled from a plausible range rather than the paper's exact published values (not fully reproducible from the paper text).
        Consistent with generating our own synthetic dataset overall.
        """
        rng = np.random.default_rng(seed)
        self.n_machines = n_machines
        self.power = rng.uniform(power_range[0], power_range[1], size=n_machines)

    def fec_from_idle_vector(self, idle_per_machine) -> float:
        """E_F = sum_j P_j^F * idle_time_j"""
        idle = np.asarray(idle_per_machine, dtype=float)
        assert idle.shape[0] == self.n_machines
        return float(np.dot(self.power, idle))

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"n_machines": self.n_machines, "power": self.power.tolist()}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "EnergyProfileManager":
        with open(path, "r") as f:
            d = json.load(f)
        mgr = cls(n_machines=d["n_machines"])
        mgr.power = np.array(d["power"], dtype=float)
        return mgr


if __name__ == "__main__":
    mgr = EnergyProfileManager(n_machines=3, seed=0)
    print(f"Per-machine power: {mgr.power}")

    # from the recursion.py self-test: idle_per_machine = [0, 30, 30]
    idle = [0.0, 30.0, 30.0]
    fec = mgr.fec_from_idle_vector(idle)
    expected = float(np.dot(mgr.power, idle))
    assert abs(fec - expected) < 1e-9
    print(f"FEC for idle={idle}: {fec:.4f}")

    # save/load round-trip
    test_path = os.path.join(tempfile.gettempdir(), "_test_energy.json")
    mgr.save(test_path)
    loaded = EnergyProfileManager.load(test_path)
    assert np.allclose(loaded.power, mgr.power)
    assert abs(loaded.fec_from_idle_vector(idle) - fec) < 1e-9
    print("[OK] save/load round-trip matches exactly")

    # sanity: zero idle -> zero energy
    assert mgr.fec_from_idle_vector([0.0, 0.0, 0.0]) == 0.0
    print("[OK] zero idle time gives zero FEC")
