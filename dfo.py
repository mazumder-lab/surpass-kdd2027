"""
Discrete First-Order Descent: batched iterative hard thresholding for the
L0-penalized sparse regression problem that uses rule as features to select from.

Runs from N starting points at once, packed as columns of [coef; intercept] of
shape (m+1, N). Each iteration takes a 1/L gradient step, then thresholds the
coefficient block using delta_j := -(L/2) coef_j^2 + rule_weight_j by setting coefficients
to 0 where delta_j > 0. Also enforces a cap on the number of nonzero features. 
Converged columns are dropped from the live set so later matrix products shrink.
"""

import warnings

import numpy as np
from numpy import ndarray
from numpy.random import Generator

from loss_functions import LIPSCHITZ_METHODS, Loss, lipschitz_constant


class DFO:
    """
    Discrete First-Order Descent algorithm via batched iterative hard thresholding.

    Attributes:
    sparsity_cap        int|None    maximum active rules per model, or None
    max_iter            int         iteration cap
    tol                 float       L-infinity coefficient-change tolerance for convergence
    support_patience    int         consecutive stable-support iters to declare convergence
    lipschitz           str         Lipschitz method, one of LIPSCHITZ_METHODS ("power" default)
    rng                 Generator   random source for the Lipschitz estimate ("power" only)
    """

    def __init__(
        self,
        sparsity_cap:     int | None = None,
        max_iter:         int = 1000,
        tol:              float = 1e-4,
        support_patience: int = 20,
        lipschitz:        str = "power",
        *,
        rng:              Generator,
    ):
        """
        Configure the DFO operator.

        Args:
            sparsity_cap (int | None): maximum active rules per column, or None
                for no cap.
            max_iter (int): iteration cap. <= 0 runs NO iterations -- run() returns
                its initial coefficients unchanged (no gradient step, no
                thresholding), the ablation switch for turning DFO off.
            tol (float): L-infinity coefficient-change tolerance for per-column
                convergence.
            support_patience (int): consecutive stable-support iterations required
                to declare convergence.
            lipschitz (str): how L is computed from the loss's curvature matrix, one of
                LIPSCHITZ_METHODS: "power" (the power-method estimate; default) or
                "eigvalsh" (exact largest eigenvalue).
            rng (Generator): random source for the power-method Lipschitz estimate.
                Required and keyword-only for every method: the estimate sets the step
                size and the thresholding cutoff, so it must descend from the user's seed
                for a run to be reproducible.

        Raises:
            ValueError: on an unknown lipschitz method.
        """
        if lipschitz not in LIPSCHITZ_METHODS:
            raise ValueError(f"unknown lipschitz method {lipschitz!r}; "
                             f"choose from {LIPSCHITZ_METHODS}")
        self.sparsity_cap = int(sparsity_cap) if sparsity_cap is not None else None
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.support_patience = int(support_patience)
        self.lipschitz = lipschitz
        self.rng = rng

    def run(
        self,
        loss:           Loss,
        apply_matrix:   ndarray,
        y:              ndarray,
        alpha:          float,
        rule_weights:   ndarray,
        init_coef:      ndarray,
        init_intercept: ndarray,
    ) -> tuple:
        """
        Run batched DFO from N starting points.

        Args:
            loss (Loss): the loss supplying the centered design matrix, gradient, and
                curvature matrix for the Lipschitz constant (via its dfo_* hooks).
            apply_matrix (ndarray): (n, m) rule-apply matrix over the search m rules and n samples.
            y (ndarray): (n,) targets.
            alpha (float): ridge penalty weight for the DFO subproblem
            rule_weights (ndarray): (m,) per-rule discrete penalties.
            init_coef (ndarray): (m, N) initial coefficients (original parameterization).
            init_intercept (ndarray): (N,) initial intercepts (original parameterization).

        Returns:
            tuple: (coef (m, N) optimized coefficients,
                    intercept (N,) optimized intercepts).
        """
        # Setup
        n_rules, n_starts = init_coef.shape
        loss.dfo_setup(apply_matrix, y, alpha)
        # L is needed only to iterate; with max_iter <= 0 (DFO off) skip its cost
        if self.max_iter > 0:
            lipschitz = lipschitz_constant(loss.dfo_curvature(), self.lipschitz, rng=self.rng)
            step = 1.0 / lipschitz
        rule_weights = np.asarray(rule_weights, dtype=np.float64)

        # Pack [coef; intercept]; each column represents a different SoR model; each row is one rule
        param = np.empty((n_rules + 1, n_starts), dtype=np.float64)
        param[:-1] = init_coef
        param[-1] = init_intercept
        param[-1] += loss._column_mean @ param[:-1]

        # Track which starting columns are still iterating; converged columns are dropped
        live_idx = np.arange(n_starts)
        live_param = param.copy()
        stable_iters = np.zeros(n_starts, dtype=np.int64)

        # Main loop
        converged = False
        for _ in range(self.max_iter):
            
            # Check if converged
            if live_idx.size == 0:
                converged = True
                break

            # 1/L gradient step, then hard thresholding
            stepped = live_param - step * loss.dfo_gradient_batch(live_param)
            self._threshold(stepped, rule_weights, lipschitz)

            # Check per-column convergence: small coefficient change or a long-stable support
            coef_change = np.max(np.abs(stepped[:-1] - live_param[:-1]), axis=0)
            support_changed = np.any((stepped[:-1] != 0) ^ (live_param[:-1] != 0), axis=0)
            stable_iters[~support_changed] += 1
            stable_iters[support_changed] = 0
            done = (coef_change < self.tol) | (stable_iters > self.support_patience)

            # Retire converged columns from the live set so later products shrink
            if done.any():
                param[:, live_idx[done]] = stepped[:, done]
                keep = ~done
                live_idx = live_idx[keep]
                live_param = stepped[:, keep]
                stable_iters = stable_iters[keep]
            else:
                live_param = stepped

        # If any columns have not converged, keep their current values
        if live_idx.size > 0:
            param[:, live_idx] = live_param
            if not converged and self.max_iter > 0:
                warnings.warn(f"DFO: {live_idx.size}/{n_starts} columns hit max_iter.")

        # Convert intercepts out of the centered design matrix
        original = loss.dfo_cleanup(param)
        return original[:-1], original[-1]

    def _threshold(
        self,
        param:        ndarray,
        rule_weights: ndarray,
        lipschitz:    float,
    ) -> None:
        """
        In-place thresholding on the coefficient block. Intercepts are untouched
        delta_j = -(L/2) coef_j^2 + rule_weight_j is the objective change from
        keeping coef_j nonzero over zeroing it; negative favors keeping it.
        
        Threshold j with positive delta_j to zero. Then, zero all coefficients
        other than the `sparsity_cap` coefficients with the most negative delta_j.

        Args:
            param (ndarray): (m+1, K) packed [coef; intercept]; thresholded in place.
            rule_weights (ndarray): (m,) per-rule penalties.
            lipschitz (float): the loss Lipschitz constant L.
        """
        # Zero coefficients whose keep-vs-zero objective change delta_j is positive
        coef = param[:-1]
        delta = -0.5 * lipschitz * coef * coef + rule_weights[:, None]
        coef[delta > 0] = 0.0

        # Enforce the per-column active-rule cap, if any
        if self.sparsity_cap is None:
            return
        over_cap = np.nonzero(np.count_nonzero(coef, axis=0) > self.sparsity_cap)[0]
        if over_cap.size == 0:
            return
        
        # For each over-cap column, keep the sparsity_cap smallest-delta rows
        drop_rows = np.argpartition(delta[:, over_cap], self.sparsity_cap, axis=0)[self.sparsity_cap:]
        coef[drop_rows, over_cap] = 0.0
