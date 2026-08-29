"""
Classical baselines -- GA, SA, NSGA-II -- comparison points only, never imported by the deployed pipeline (ig_vnd.py).

GA/NSGA-II: thin pymoo wrappers, default hyperparameters, no tuning.
SA: hand-rolled -- pymoo has no permutation SA, and mlrose-hiive (the library alternative) has a broken dependency chain (needs
joblib<1.3, conflicts with scikit-learn's joblib>=1.3.0).
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import PermutationRandomSampling
from pymoo.operators.crossover.ox import OrderCrossover
from pymoo.operators.mutation.inversion import InversionMutation
from pymoo.termination import get_termination
from pymoo.optimize import minimize

from baseline.fitness import evaluate_sequence


class _GAProblem(ElementwiseProblem):
    def __init__(self, P, mgr, w_ms, w_e):
        super().__init__(n_var=P.shape[0], n_obj=1, n_constr=0, xl=0, xu=P.shape[0] - 1, vtype=int)
        self.P, self.mgr, self.w_ms, self.w_e = P, mgr, w_ms, w_e

    def _evaluate(self, x, out, *a, **kw):
        out["F"] = evaluate_sequence(x, self.P, self.mgr, self.w_ms, self.w_e)["scalarized"]


def _pymoo_setup(pop_size, n_gen, algo_cls, **algo_kwargs):
    algorithm = algo_cls(
        pop_size=pop_size, sampling=PermutationRandomSampling(),
        crossover=OrderCrossover(), mutation=InversionMutation(),
        eliminate_duplicates=True, **algo_kwargs,
    )
    return algorithm, get_termination("n_gen", n_gen)


def run_ga(processing_times, energy_manager, w_makespan=0.5, w_energy=0.5,
           pop_size=50, n_gen=100, seed=0) -> dict:
    problem = _GAProblem(processing_times, energy_manager, w_makespan, w_energy)
    algorithm, term = _pymoo_setup(pop_size, n_gen, GA)
    res = minimize(problem, algorithm, term, seed=seed, verbose=False)
    return evaluate_sequence(res.X.astype(int).tolist(), processing_times, energy_manager, w_makespan, w_energy)


def run_sa(processing_times, energy_manager, w_makespan=0.5, w_energy=0.5,
           n_iterations=2000, initial_temp=100.0, cooling_rate=0.995, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    n_jobs = processing_times.shape[0]
    current = rng.permutation(n_jobs)
    current_cost = evaluate_sequence(current, processing_times, energy_manager,
                                      w_makespan, w_energy)["scalarized"]
    best, best_cost, temp = current.copy(), current_cost, initial_temp

    for _ in range(n_iterations):
        i, j = rng.choice(n_jobs, size=2, replace=False)
        candidate = current.copy()
        candidate[i], candidate[j] = candidate[j], candidate[i]
        candidate_cost = evaluate_sequence(candidate, processing_times, energy_manager,
                                            w_makespan, w_energy)["scalarized"]
        delta = candidate_cost - current_cost
        if delta < 0 or rng.random() < np.exp(-delta / max(temp, 1e-9)):
            current, current_cost = candidate, candidate_cost
            if current_cost < best_cost:
                best, best_cost = current.copy(), current_cost
        temp *= cooling_rate

    return evaluate_sequence(best, processing_times, energy_manager, w_makespan, w_energy)


class _NSGA2Problem(ElementwiseProblem):
    def __init__(self, P, mgr):
        super().__init__(n_var=P.shape[0], n_obj=2, n_constr=0, xl=0, xu=P.shape[0] - 1, vtype=int)
        self.P, self.mgr = P, mgr

    def _evaluate(self, x, out, *a, **kw):
        r = evaluate_sequence(x, self.P, self.mgr, 0.5, 0.5)
        out["F"] = [r["makespan"], r["fec"]]


def run_nsga2(processing_times, energy_manager, w_makespan=0.5, w_energy=0.5,
              pop_size=50, n_gen=100, seed=0) -> dict:
    """Returns the front point matching (w_makespan, w_energy), plus the full front."""
    problem = _NSGA2Problem(processing_times, energy_manager)
    algorithm, term = _pymoo_setup(pop_size, n_gen, NSGA2)
    res = minimize(problem, algorithm, term, seed=seed, verbose=False)

    F, X = res.F, res.X.astype(int)
    norm = (F - F.min(axis=0)) / np.maximum(F.max(axis=0) - F.min(axis=0), 1e-9)
    best_idx = int(np.argmin(w_makespan * norm[:, 0] + w_energy * norm[:, 1]))

    result = evaluate_sequence(X[best_idx].tolist(), processing_times, energy_manager,
                                w_makespan, w_energy)
    result["pareto_front"] = F.tolist()
    return result
