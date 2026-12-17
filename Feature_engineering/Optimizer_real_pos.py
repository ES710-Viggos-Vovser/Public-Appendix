import os
# Force Dr.Jit / Mitsuba / TensorFlow onto CPU (LLVM) so 20 workers don't collide on GPU/OptiX contexts
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# Prevent each worker's LLVM/OpenMP runtime from spawning 20 threads each (20x20 = 400 threads)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import multiprocessing as mp
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import direct

TOL = 1e-2
MAX_ITER = 500
OFFSET = 1.5
N_WORKERS = 20

_worker_room = None
_nmse_fn = None


def init_worker():
    """Import Sionna/Dr.Jit inside each spawned worker so contexts never collide."""
    global _worker_room, _nmse_fn
    import drjit as dr
    from feature_extraction import NMSE_Power
    import Baenkeren.Bench as bn

    # Limit Dr.Jit's internal thread pool to 1 thread per worker process
    dr.set_thread_count(1)

    _nmse_fn = NMSE_Power
    _worker_room = bn.SionnaRoom()
    _worker_room.setup_room()


class StopSearch(Exception):
    """Raised to abort an optimizer once budget or tolerance is hit."""


class BudgetedObjective:
    def __init__(self, room, meas, max_evals, tol):
        self.room, self.meas = room, meas
        self.max_evals, self.tol = max_evals, tol
        self.n_evals = 0
        self.best_loss = np.inf
        self.best_pos = None
        self.stop_reason = "optimizer converged on its own"

    def __call__(self, pos):
        if self.n_evals >= self.max_evals:
            self.stop_reason = "max evaluations reached"
            raise StopSearch
        self.room.set_pos(pos)
        loss = _nmse_fn(self.room.get_H_est().T, self.meas)
        self.n_evals += 1
        if loss < self.best_loss:
            self.best_loss, self.best_pos = loss, np.array(pos, dtype=float)
        if loss <= self.tol:
            self.stop_reason = "loss <= TOL"
            raise StopSearch
        return loss


def run_direct(meas, room, tol, bounds, max_evals):
    obj = BudgetedObjective(room, meas, max_evals, tol)
    try:
        direct(
            func=obj,
            bounds=bounds,
            maxfun=max_evals,
            maxiter=max_evals,
            len_tol=1e-12,
            vol_tol=1e-60,
        )
    except StopSearch:
        pass
    return obj


def process_row(task):
    """Worker function executed in parallel for a single measurement."""
    idx, H_meas, p0_curr = task
    bounds = [
        (max(p0_curr[0] - OFFSET, _worker_room.X_MIN), min(p0_curr[0] + OFFSET, _worker_room.X_MAX)),
        (max(p0_curr[1] - OFFSET, _worker_room.Y_MIN), min(p0_curr[1] + OFFSET, _worker_room.Y_MAX)),
        (max(p0_curr[2] - OFFSET, _worker_room.Z_MIN), min(p0_curr[2] + OFFSET, _worker_room.Z_MAX)),
    ]

    start = time.perf_counter()
    res = run_direct(H_meas, _worker_room, TOL, bounds, MAX_ITER)
    elapsed = time.perf_counter() - start

    return idx, res.best_pos, elapsed


if __name__ == "__main__":
    # Use "spawn" instead of Linux's default "fork" so Dr.Jit initializes cleanly per worker
    ctx = mp.get_context("spawn")

    data = pd.read_pickle("./GT_meas/Test_set.pickle").reset_index(drop=True)
    n_total = len(data)

    P_0 = np.vstack(data["P_0"].to_numpy())
    CIRS = np.stack(data["CIR"].to_numpy())

    tasks = [(i, CIRS[i], P_0[i]) for i in range(n_total)]

    P_EST = [None] * n_total
    T_span = [None] * n_total

    print(f"Starting parallel optimization for {n_total} rows across {N_WORKERS} workers...")
    wall_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx, initializer=init_worker) as executor:
        for completed, (idx, best_pos, elapsed) in enumerate(executor.map(process_row, tasks, chunksize=4), 1):
            P_EST[idx] = best_pos
            T_span[idx] = elapsed
            if completed % 50 == 0 or completed == n_total:
                print(f"Progress: {completed}/{n_total} ({completed / n_total:.1%}) | Wall time: {time.perf_counter() - wall_start:.1f}s")

    resultat = pd.DataFrame({
        "P": data["P"].tolist(),
        "P_0": data["P_0"].tolist(),
        "p_est": P_EST,
        "t_span": T_span,
    })

    resultat.to_pickle("./GT_meas/Test_set_direct.pickle")
    print(f"Done! Processed {len(resultat)} runs in {time.perf_counter() - wall_start:.2f}s wall time.")