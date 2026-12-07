"""
Per-sample losses for sum-of-rules training.

Each loss provides the per-sample derivatives l_i'(phi), l_i''(phi) in the
linear predictor phi = intercept + apply @ coef, the batched gradient and
curvature matrix for the DFO operator, and batched_refit. The DFO Lipschitz constant is the
curvature matrix's largest eigenvalue (lipschitz_constant): the power-method estimate by default,
or exact (eigvalsh).

batched_refit refits each model by activation-pattern bucketing: rule-application
columns are binary, so the n samples collapse into their distinct 0/1 patterns
over the model's support, and every sufficient statistic is exact at the pattern level.
This reduces the number of rows in a design matrix from the number of samples
to the number of unique patterns in the rule activations.

The batched solve groups models by support size, pads each model's patterns to a
common count, and stacks them, so one batched matmul builds every (chunk, d, d)
Gram/Hessian and one np.linalg.solve computes the chunk together. Each group is
chunked so the padded tensor stays under a memory budget. LinearRegression
supplies the closed-form ridge solve; LogisticRegression a warm-started batched
Newton (IRLS) that freezes converged models within the batch.

For DFO, the losses center the design columns so the iterated intercept is the
centered b' = b + x_mean @ coef (smaller Lipschitz constant, larger 1/L step);
dfo_cleanup undoes that change of variables.
"""

import numpy as np
from numpy import ndarray


def _sigmoid(x: ndarray) -> ndarray:
    """
    Logistic sigmoid 1 / (1 + exp(-x)).

    Args:
        x (ndarray): the linear predictor.

    Returns:
        ndarray: sigmoid(x), same shape.
    """
    out = np.empty_like(x, dtype=np.float64)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


# Scale factor applied to every largest-eigenvalue computation for the DFO Lipschitz constant.
# With the exact eigenvalue it makes L > lambda_max strictly (the strict-decrease condition of the
# DFO convergence result) and absorbs eigvalsh's rounding; with the power method it is a safety
# factor only, not a guarantee.
LIPSCHITZ_CORRECTION = 1.01

# Methods for the DFO Lipschitz constant (lipschitz_constant): "power" (10 power iterations, the
# default) or "eigvalsh" (exact).
LIPSCHITZ_METHODS = ("eigvalsh", "power")


def power_method(
    matrix:     ndarray,
    n_iters:    int = 10,
    correction: float = LIPSCHITZ_CORRECTION,
    *,
    rng:        np.random.Generator,
) -> float:
    """
    Upper-bound estimate of the largest eigenvalue of a symmetric PSD matrix.

    Args:
        matrix (ndarray): a symmetric PSD matrix.
        n_iters (int): number of power-iteration steps.
        correction (float): scale factor (>= 1) making the estimate an upper bound.
        rng (Generator): random source for the starting vector. Required, and
            keyword-only, so that a caller cannot silently fall back to fresh OS
            entropy: the estimate sets the DFO step size and the hard-thresholding
            cutoff, so an unseeded draw here makes a whole run irreproducible.

    Returns:
        float: the (upper-bounded) largest-eigenvalue estimate (>= 1e-12).
    """
    # Initialize random vector
    vector = rng.standard_normal(matrix.shape[0])
    vector /= np.linalg.norm(vector)
    
    # Power method iteration
    for _ in range(n_iters):
        vector = matrix @ vector
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
            
    # Add correction/factor of safety
    return max(correction * float(vector @ (matrix @ vector)), 1e-12)


def exact_max_eigenvalue(
    matrix:     ndarray,
    correction: float = LIPSCHITZ_CORRECTION,
) -> float:
    """
    Largest eigenvalue of a symmetric PSD matrix, computed exactly by a full symmetric
    eigendecomposition (np.linalg.eigvalsh), times a correction factor.

    Args:
        matrix (ndarray): a symmetric PSD matrix.
        correction (float): scale factor (>= 1); > 1 makes the result strictly exceed the
            largest eigenvalue and absorbs the eigendecomposition's rounding.

    Returns:
        float: correction x the largest eigenvalue (>= 1e-12).
    """
    # eigvalsh returns the eigenvalues in ascending order
    largest = float(np.linalg.eigvalsh(matrix)[-1])
    return max(correction * largest, 1e-12)


def lipschitz_constant(
    matrix: ndarray,
    method: str = "power",
    *,
    rng:    np.random.Generator,
) -> float:
    """
    The DFO Lipschitz constant: correction x the largest eigenvalue of a loss's curvature
    matrix (Loss.dfo_curvature), by the chosen method.

    Args:
        matrix (ndarray): a symmetric PSD curvature matrix.
        method (str): one of LIPSCHITZ_METHODS. "power" (default) estimates the largest
            eigenvalue with power_method, which can fall short when the top two eigenvalues
            are close; "eigvalsh" computes it exactly, so the result is a true upper bound.
        rng (Generator): random source for the power-method start vector. Required for both
            methods (and unused by "eigvalsh") so the caller's random stream does not depend
            on the method.

    Returns:
        float: the Lipschitz constant (>= 1e-12).

    Raises:
        ValueError: on an unknown method.
    """
    # Look power_method up at call time (not through a table built at import), so a
    # module-level wrapper such as the Lipschitz-validation recorder still sees every call.
    if method == "eigvalsh":
        return exact_max_eigenvalue(matrix)
    if method == "power":
        return power_method(matrix, rng=rng)
    raise ValueError(f"unknown Lipschitz method {method!r}; choose from {LIPSCHITZ_METHODS}")


# Diagonal jitter applied to Gram matrices to force PSD
_SOLVE_FLOOR = 1e-10

# Memory budget / model cap for one stacked pattern chunk (chunk, Cmax, d) in batched_refit.
# Ensures the padded pattern tensor stays within the budget.
_CHUNK_BUDGET_BYTES = 256 * 1024 * 1024
_MAX_CHUNK_MODELS = 128


class Loss:
    """
    Base loss: inverse-link transform, centering helpers, and the batched refit driver.
    """

    @staticmethod
    def transform(linear_pred: ndarray) -> ndarray:
        """
        Inverse link from the linear predictor to output space.

        Args:
            linear_pred (ndarray): the linear predictor phi.

        Returns:
            ndarray: the output-space prediction.
        """
        return linear_pred

    def _centered_design(self, apply_matrix: ndarray) -> ndarray:
        """
        Column-center the rule-apply matrix and append a ones column (for the intercept).
        Cache ``self._column_mean`` for dfo_cleanup.

        Args:
            apply_matrix (ndarray): (n, m) rule-apply matrix.

        Returns:
            ndarray: the (n, m+1) centered design (centered columns + ones column).
        """
        apply_matrix = np.asarray(apply_matrix, dtype=np.float64)
        self._column_mean = apply_matrix.mean(axis=0)
        return np.column_stack([apply_matrix - self._column_mean,
                                np.ones(apply_matrix.shape[0])])

    def dfo_cleanup(self, packed: ndarray) -> ndarray:
        """
        Convert the centered intercept b' back to b = b' - x_mean @ coef.

        Args:
            packed (ndarray): a packed (m+1,) vector or an (m+1, K) batch.

        Returns:
            ndarray: the same shape with the intercept row un-centered.
        """
        out = packed.copy()
        out[-1] -= self._column_mean @ packed[:-1]
        return out

    # ----- batched refit (RefitOnSupport over many models at once) -----

    def batched_refit(
        self,
        design:     ndarray,
        y:          ndarray,
        supports:   list,
        warm_coefs: list | None = None,
        alpha:      float = 0.0,
    ) -> tuple:
        """
        Refit (coef, intercept, loss) for many models sharing a column pool.

        Each model's support is bucketed into its distinct activation patterns; the
        per-model systems are then padded to a common pattern count and STACKED into 
        one tensor so one batched matmul builds every (chunk, d, d) Gram/Hessian and one
        np.linalg.solve computes them together. Models are grouped by support size
        (a batch needs a uniform system size) and each group is chunked so the
        padded pattern tensor (chunk, Cmax, d) stays under a resource budget.

        Args:
            design (ndarray): (n_active, n_pool) pooled rule-application matrix,
                taken as binary.
            y (ndarray): (n_active,) targets on the active sample.
            supports (list): int index arrays into design matrix columns, one per model
                (the model's rules).
            warm_coefs (list | None): optional (coef, intercept) warm starts aligned
                to supports; used by iterative losses, ignored by closed-form ones.
            alpha (float): ridge coefficient on the rule coefficients (not the intercept).

        Returns:
            tuple: (coefs list of (len(support),) arrays, None for an empty support;
                    intercepts (n_models,) array;
                    losses (n_models,) array),
                    all aligned to ``supports``.
        """
        # Setup
        y = np.asarray(y, dtype=np.float64)
        n_active = design.shape[0]
        n_models = len(supports)
        coefs: list = [None] * n_models
        intercepts = np.zeros(n_models, dtype=np.float64)
        losses = np.zeros(n_models, dtype=np.float64)

        # Bucket every nonempty model by activation pattern. Grouped models by support size.
        buckets: dict = {}
        by_size: dict = {}
        for model_idx, support in enumerate(supports):
            support = np.asarray(support, dtype=np.intp)
            if support.size == 0:
                continue    # empty model: (None coef, 0 intercept, 0 loss), as before
            buckets[model_idx] = self._bucket(design[:, support], y)
            by_size.setdefault(support.size, []).append(model_idx)

        # Solve each model chunk
        for size, model_idxs in by_size.items():
            
            # Sort by pattern count so each chunk pads to a tight common maximum size.
            model_idxs = sorted(model_idxs, key=lambda i: buckets[i][0].shape[0])
            
            # Solve chunks
            for chunk in self._chunk_models(model_idxs, buckets, size):
                
                # Make chunks
                patterns, counts, sum_y, sum_y2 = self._stack_patterns(chunk, buckets, size)
                
                # Warm-start parameters
                warm_coef, warm_intercept = self._gather_warm(warm_coefs, chunk, size)
                
                # Solve
                coef_chunk, intercept_chunk, loss_chunk = self._fit_chunk_bucketed(
                    patterns, counts, sum_y, sum_y2, n_active, alpha, warm_coef, warm_intercept)
                
                # Collect parameters
                for offset, model_idx in enumerate(chunk):
                    coefs[model_idx] = coef_chunk[offset]
                    intercepts[model_idx] = intercept_chunk[offset]
                    losses[model_idx] = loss_chunk[offset]
        return coefs, intercepts, losses

    @staticmethod
    def _chunk_models(model_idxs: list, buckets: dict, size: int):
        """
        Yield lists of model indices whose padded pattern tensor
        (chunk, Cmax, size) fits _CHUNK_BUDGET_BYTES. model_idxs must
        be given sorted by pattern count so that the padding stays tight.

        Args:
            model_idxs (list): model indices, sorted by pattern count.
            buckets (dict): model_idx -> the model's bucketed statistics.
            size (int): the shared support size of this group.

        Yields:
            list: model indices forming one within-budget chunk.
        """
        start = 0
        while start < len(model_idxs):
            chunk: list = []
            cmax = 0
            for model_idx in model_idxs[start:]:
                next_cmax = max(cmax, buckets[model_idx][0].shape[0])
                
                # If chunk is full, then move onto the next chunk
                if chunk and (len(chunk) >= _MAX_CHUNK_MODELS
                              or (len(chunk) + 1) * next_cmax * size * 8 > _CHUNK_BUDGET_BYTES):
                    break

                chunk.append(model_idx)
                cmax = next_cmax
            start += len(chunk)
            yield chunk

    @staticmethod
    def _stack_patterns(chunk: list, buckets: dict, size: int) -> tuple:
        """
        Pad each model's patterns to the chunk's max pattern count and stack.
        Padded rows carry zero count and a zero pattern.

        Args:
            chunk (list): the model indices in this chunk.
            buckets (dict): model_idx -> the model's bucketed statistics.
            size (int): the shared support size (d).

        Returns:
            tuple: (patterns (chunk, Cmax, size),
                    counts (chunk, Cmax),
                    sum_y (chunk, Cmax),
                    sum_y2 (chunk, Cmax)).
        """
        # Setup
        cmax = max(buckets[i][0].shape[0] for i in chunk)
        n_chunk = len(chunk)
        patterns = np.zeros((n_chunk, cmax, size), dtype=np.float64)
        counts = np.zeros((n_chunk, cmax), dtype=np.float64)
        sum_y = np.zeros((n_chunk, cmax), dtype=np.float64)
        sum_y2 = np.zeros((n_chunk, cmax), dtype=np.float64)
        
        # Fill in statistics
        for offset, model_idx in enumerate(chunk):
            model_patterns, model_counts, model_sum_y, model_sum_y2 = buckets[model_idx]
            n_pat = model_patterns.shape[0]
            patterns[offset, :n_pat] = model_patterns
            counts[offset, :n_pat] = model_counts
            sum_y[offset, :n_pat] = model_sum_y
            sum_y2[offset, :n_pat] = model_sum_y2
        return patterns, counts, sum_y, sum_y2

    @staticmethod
    def _gather_warm(warm_coefs: list | None, chunk: list, size: int) -> tuple:
        """
        Stack the chunk's warm starts; zeros when no warm start is supplied.

        Args:
            warm_coefs (list | None): per-model (coef, intercept) warm starts, or None.
            chunk (list): the model indices in this chunk.
            size (int): the shared support size (d).

        Returns:
            tuple: (warm_coef (chunk, size),
                    warm_intercept (chunk,)).
        """
        warm_coef = np.zeros((len(chunk), size), dtype=np.float64)
        warm_intercept = np.zeros(len(chunk), dtype=np.float64)
        if warm_coefs is not None:
            for offset, model_idx in enumerate(chunk):
                coef, intercept = warm_coefs[model_idx]
                warm_coef[offset] = coef
                warm_intercept[offset] = intercept
        return warm_coef, warm_intercept

    @staticmethod
    def _bucket(support_design: ndarray, y: ndarray) -> tuple:
        """
        Collapse the n samples into the distinct activation patterns of one model's support.

        Args:
            support_design (ndarray): (n, d) binary activation columns of one model's support.
            y (ndarray): (n,) targets.

        Returns:
            tuple: (patterns (C, d) float64 distinct 0/1 rows,
                    counts (C,) samples per pattern,
                    sum_y (C,) per-pattern target sum,
                    sum_y2 (C,) per-pattern target-squared sum).
        """
        # Setup activations/design matrix
        activations = np.ascontiguousarray(support_design, dtype=bool)
        n, d = activations.shape
        
        # For <= 63 columns, pack each activation row into one uint64 key and sort scalars;
        # much cheaper than the else branch
        if d <= 63:
            bit_weights = np.uint64(1) << np.arange(d, dtype=np.uint64)
            keys = (activations.astype(np.uint64) * bit_weights).sum(axis=1)       # (n,) pattern id
            unique_keys, inverse, counts = np.unique(
                keys, return_inverse=True, return_counts=True)
            patterns = ((unique_keys[:, None] >> np.arange(d, dtype=np.uint64))
                        & np.uint64(1)).astype(np.float64)                          # (C, d)
        else:
            unique_rows, inverse, counts = np.unique(
                activations, axis=0, return_inverse=True, return_counts=True)
            patterns = unique_rows.astype(np.float64)
            
        # Aggregate by pattern frequency
        inverse = np.asarray(inverse).reshape(-1)
        n_patterns = counts.shape[0]
        sum_y = np.bincount(inverse, weights=y, minlength=n_patterns)
        sum_y2 = np.bincount(inverse, weights=y * y, minlength=n_patterns)
        return patterns, counts.astype(np.float64), sum_y, sum_y2

    def refit_on_support(
        self,
        apply_matrix:   ndarray,
        y:              ndarray,
        alpha:          float,
        init_coef:      ndarray | None = None,
        init_intercept: float | None = None,
    ) -> tuple:
        """
        Single-model convenience wrapper over batched_refit.
        The whole apply_matrix is one support.

        Args:
            apply_matrix (ndarray): (n, m) rule-apply matrix (the single support).
            y (ndarray): (n,) targets.
            alpha (float): ridge coefficient on the rule coefficients.
            init_coef (ndarray | None): optional warm-start coefficients.
            init_intercept (float | None): optional warm-start intercept.

        Returns:
            tuple: (coef (m,) array, intercept float).
        """
        warm = None if init_coef is None else [
            (np.asarray(init_coef, dtype=np.float64), float(init_intercept or 0.0))]
        supports = [np.arange(apply_matrix.shape[1], dtype=np.intp)]
        coefs, intercepts, _ = self.batched_refit(
            apply_matrix, y, supports, warm_coefs=warm, alpha=alpha)
        return coefs[0], float(intercepts[0])


class LinearRegression(Loss):
    """
    Squared error: Identity inverse link.
    l_i(phi) = (phi - y_i)^2
    l_i'(phi) = 2(phi - y_i)
    l_i''(phi) = 2
    """

    def per_sample_first_derivative(self, y: ndarray, y_pred: ndarray) -> ndarray:
        """Per-sample l'(phi) = 2(y_pred - y)."""
        return 2.0 * (y_pred - y)

    def per_sample_second_derivative(self, y: ndarray, y_pred: ndarray) -> ndarray:
        """Per-sample l''(phi) = 2 (constant)."""
        return np.full(y_pred.shape, 2.0)

    def aggregate_loss(self, y: ndarray, y_pred: ndarray, alpha: float, coef: ndarray) -> float:
        """Mean squared error plus the ridge penalty alpha * ||coef||^2."""
        residual = y_pred - y
        return float(np.mean(residual * residual) + alpha * float(coef @ coef))

    def dfo_setup(self, apply_matrix: ndarray, y: ndarray, alpha: float) -> None:
        """Cache the centered ridge system (hessian, offset) and precompute gradient information."""
        n_samples, n_rules = apply_matrix.shape
        design = self._centered_design(apply_matrix)
        self._hessian = (2.0 / n_samples) * (design.T @ design)
        self._offset = (2.0 / n_samples) * (design.T @ y)
        self._hessian[np.arange(n_rules), np.arange(n_rules)] += 2.0 * alpha

    def dfo_gradient_batch(self, packed_batch: ndarray) -> ndarray:
        """Batched gradient hessian @ packed_batch - offset for the centered system."""
        return self._hessian @ packed_batch - self._offset[:, None]

    def dfo_curvature(self) -> ndarray:
        """
        Curvature matrix whose largest eigenvalue is the DFO Lipschitz constant: the cached
        Hessian of the centered ridge system (constant in the iterate).

        Returns:
            ndarray: the (m+1, m+1) symmetric PSD Hessian.
        """
        return self._hessian

    def _fit_chunk_bucketed(
        self,
        patterns:       ndarray,
        counts:         ndarray,
        sum_y:          ndarray,
        sum_y2:         ndarray,
        n:              int,
        alpha:          float,
        warm_coef:      ndarray,
        warm_intercept: ndarray,
    ) -> tuple:
        """
        Closed-form ridge least squares for a whole chunk of models at once, on the
        stacked pattern-level statistics. Per model, minimizes
        (1/n)||y - (b + P coef)||^2 + alpha||coef||^2 over centered data.

        Args:
            patterns (ndarray): (chunk, Cmax, d) padded distinct patterns.
            counts (ndarray): (chunk, Cmax) samples per pattern.
            sum_y (ndarray): (chunk, Cmax) per-pattern target sum.
            sum_y2 (ndarray): (chunk, Cmax) per-pattern target-squared sum.
            n (int): number of active samples.
            alpha (float): ridge coefficient.
            warm_coef (ndarray): unused (closed-form).
            warm_intercept (ndarray): unused (closed-form).

        Returns:
            tuple: (coef (chunk, d),
                    intercept (chunk,),
                    loss (chunk,)).
        """
        # Build the Gram matrix from the pattern counts
        n_chunk, cmax, d = patterns.shape
        weighted = patterns * counts[:, :, None]                          # (c, Cmax, d)  n_c-weighted rows
        gram = weighted.transpose(0, 2, 1) @ patterns                     # (c, d, d)     P^T diag(n_c) P

        # Center the Gram/target so the intercept stays unpenalized
        rule_target = (patterns * sum_y[:, :, None]).sum(axis=1)          # (c, d)        P^T sum_y
        column_mean = weighted.sum(axis=1) / n                            # (c, d)        per-rule coverage
        y_mean = sum_y.sum(axis=1) / n                                    # (c,)          target mean
        gram -= n * column_mean[:, :, None] * column_mean[:, None, :]     # (c, d, d)     center columns
        rule_target -= n * column_mean * y_mean[:, None]                  # (c, d)        center target
        diagonal = np.arange(d)
        gram[:, diagonal, diagonal] += max(n * alpha, _SOLVE_FLOOR)       # ridge + solve floor on the diagonal

        # Solve the centered equations, then uncenter the intercept
        coef = np.linalg.solve(gram, rule_target[:, :, None])[:, :, 0]    # (c, d)        coefficients
        intercept = y_mean - (coef * column_mean).sum(axis=1)            # (c,)          recovered intercept

        # Score loss using pattern-level sum of squared errors plus the ridge penalty
        pattern_pred = intercept[:, None] + (patterns @ coef[:, :, None])[:, :, 0]   # (c, Cmax)  fitted values
        sse = (sum_y2 - 2.0 * pattern_pred * sum_y
               + counts * pattern_pred * pattern_pred).sum(axis=1)        # (c,)          sum of squared error
        loss = sse / n + alpha * (coef * coef).sum(axis=1)               # (c,)          mean SSE + ridge
        return coef, intercept, loss


class LogisticRegression(Loss):
    """
    Logistic loss:  sigmoid link, y_i in {0, 1}.
    l_i(phi)   = softplus(phi) - y_i phi
    l_i'(phi)  = sigma(phi) - y_i
    l_i''(phi) = sigma(phi) (1 - sigma(phi)).
    
    Refit is a warm-started, ridge-penalized batched Newton solve.
    (Iterative reweighted least squares)

    Attributes:
    newton_max_iter   int     max IRLS iterations per refit
    newton_tol        float   relative step tolerance for IRLS convergence
    """

    def __init__(self, newton_max_iter: int = 25, newton_tol: float = 1e-4):
        """
        Args:
            newton_max_iter (int): max IRLS iterations per refit.
            newton_tol (float): relative step tolerance for IRLS convergence.
        """
        self.newton_max_iter = int(newton_max_iter)
        self.newton_tol = float(newton_tol)

    @staticmethod
    def transform(linear_pred: ndarray) -> ndarray:
        """Sigmoid inverse link P(y=1) = sigma(phi)."""
        return _sigmoid(linear_pred)

    def per_sample_first_derivative(self, y: ndarray, y_pred: ndarray) -> ndarray:
        """Per-sample l'(phi) = sigma(phi) - y."""
        return _sigmoid(y_pred) - y

    def per_sample_second_derivative(self, y: ndarray, y_pred: ndarray) -> ndarray:
        """Per-sample l''(phi) = sigma(phi)(1 - sigma(phi))."""
        prob = _sigmoid(y_pred)
        return prob * (1.0 - prob)

    def aggregate_loss(self, y: ndarray, y_pred: ndarray, alpha: float, coef: ndarray) -> float:
        """Mean logistic loss plus the ridge penalty alpha * ||coef||^2."""
        per_sample = np.logaddexp(0.0, y_pred) - y * y_pred
        return float(np.mean(per_sample) + alpha * float(coef @ coef))

    def dfo_setup(self, apply_matrix: ndarray, y: ndarray, alpha: float) -> None:
        """Cache the centered design, targets, and alpha (the Hessian depends on the
        iterate, so it is not precomputed)."""
        self._design = self._centered_design(apply_matrix)
        self._y = y
        self._alpha = alpha

    def dfo_gradient_batch(self, packed_batch: ndarray) -> ndarray:
        """Batched logistic gradient (1/n) design^T (sigma(design @ param) - y),
        plus the ridge term on the rule block."""
        n_samples = self._design.shape[0]
        prob = _sigmoid(self._design @ packed_batch)               # (n, K)
        residual = prob - self._y[:, None]
        grad = (1.0 / n_samples) * (self._design.T @ residual)     # (m+1, K)
        grad[:-1] += 2.0 * self._alpha * packed_batch[:-1]
        return grad

    def dfo_curvature(self) -> ndarray:
        """
        Curvature matrix whose largest eigenvalue is the DFO Lipschitz constant: the
        iterate-independent Hessian bound (1/4n) design^T design + 2 alpha I (on the rule block),
        from sigma(1-sigma) <= 1/4. It dominates the Hessian at every iterate.

        Returns:
            ndarray: the (m+1, m+1) symmetric PSD bound matrix.
        """
        n_samples, n_cols = self._design.shape
        bound = (1.0 / (4.0 * n_samples)) * (self._design.T @ self._design)
        rule_block = np.arange(n_cols - 1)
        bound[rule_block, rule_block] += 2.0 * self._alpha
        return bound

    def _fit_chunk_bucketed(
        self,
        patterns:       ndarray,
        counts:         ndarray,
        sum_y:          ndarray,
        sum_y2:         ndarray,
        n:              int,
        alpha:          float,
        warm_coef:      ndarray,
        warm_intercept: ndarray,
    ) -> tuple:
        """
        Warm-started batched Newton (IRLS) for a whole chunk of models at once, on
        the stacked pattern-level statistics, with unpenalized intercept.
        
        The whole chunk's (chunk, d+1, d+1) systems are built and solved in one batched
        call, and converged models are frozen (zero step) but kept in the batch to avoid
        expensive matrix reconstruction.

        Args:
            patterns (ndarray): (chunk, Cmax, d) padded distinct patterns.
            counts (ndarray): (chunk, Cmax) samples per pattern.
            sum_y (ndarray): (chunk, Cmax) per-pattern target sum.
            sum_y2 (ndarray): unused.
            n (int): number of active samples.
            alpha (float): ridge coefficient.
            warm_coef (ndarray): (chunk, d) warm-start coefficients.
            warm_intercept (ndarray): (chunk,) warm-start intercepts.

        Returns:
            tuple: (coef (chunk, d),
                    intercept (chunk,),
                    loss (chunk,)).
        """
        # Augment each pattern with an intercept column and pack the warm start into theta
        n_chunk, cmax, d = patterns.shape
        ones = np.ones((n_chunk, cmax, 1), dtype=np.float64)
        augmented = np.concatenate([patterns, ones], axis=2)             # (c, Cmax, d+1)  [P | 1]
        augmented_t = augmented.transpose(0, 2, 1)                       # (c, d+1, Cmax)
        theta = np.concatenate([warm_coef, warm_intercept[:, None]], axis=1)   # (c, d+1)  [coef | intercept]
        rule_block = np.arange(d)                                        # (d,)          ridge-penalized cols
        all_cols = np.arange(d + 1)
        active = np.ones(n_chunk, dtype=bool)                            # (c,)          models still stepping

        for _ in range(self.newton_max_iter):
            # Pattern-level gradient with the ridge term
            prob = _sigmoid((augmented @ theta[:, :, None])[:, :, 0])    # (c, Cmax)     fitted probabilities
            residual = counts * prob - sum_y                            # (c, Cmax)     n_c p - sum_y
            grad = (augmented_t @ residual[:, :, None])[:, :, 0] / n     # (c, d+1)      mean gradient
            grad[:, rule_block] += 2.0 * alpha * theta[:, rule_block]    # (c, d)        + ridge

            # Pattern-level Hessian with ridge
            weight = counts * prob * (1.0 - prob)                       # (c, Cmax)     IRLS weights
            hessian = (augmented_t @ (weight[:, :, None] * augmented)) / n   # (c, d+1, d+1)  P^T W P
            hessian[:, rule_block, rule_block] += 2.0 * alpha           # ridge on the rule block
            hessian[:, all_cols, all_cols] += _SOLVE_FLOOR              # solve floor on the diagonal

            # Newton step; freeze converged models but keep them in the batch
            step = np.linalg.solve(hessian, grad[:, :, None])[:, :, 0]  # (c, d+1)      Newton step
            step[~active] = 0.0                                         # freeze converged
            theta = theta - step
            step_norm = np.linalg.norm(step, axis=1)                    # (c,)          per-model step size
            converged = step_norm < self.newton_tol * np.maximum(1.0, np.linalg.norm(theta, axis=1))
            active &= ~converged
            if not active.any():
                break

        # Pattern-level logistic loss plus the ridge penalty
        coef, intercept = theta[:, :d], theta[:, d]                     # (c, d), (c,)
        phi = (augmented @ theta[:, :, None])[:, :, 0]                  # (c, Cmax)     final linear predictor
        per_pattern = counts * np.logaddexp(0.0, phi) - sum_y * phi     # (c, Cmax)     softplus(phi) - y phi
        loss = per_pattern.sum(axis=1) / n + alpha * (coef * coef).sum(axis=1)   # (c,)  mean loss + ridge
        return coef, intercept, loss
