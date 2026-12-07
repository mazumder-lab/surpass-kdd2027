"""
Objective-weight selection for Surpass: each generation's weights ``lambda`` in the scalarization
loss + sum_k lambda_k complexity_k.

compute_simplex_weights (Surpass's default, "simplex") draws w uniformly from the simplex over
(loss, complexity_1..K) and applies it to the frontier-range-normalized objectives, giving
lambda_k = (w_k / w_0) (R_0 / R_k).

compute_objective_weights ("adaptive") is the paper's original ObjectiveWeights, kept for
reproducibility: a frontier SoR model is randomly selected based on distance to nearest neighbors
in objective space, and the hyperplane through it and its nearest neighbors,
loss + sum_k lambda_k complexity_k = const, is solved for lambda.

On dropout generations lambda is zero for every strategy; the model is scored on pure loss to
bias the search toward difficult-to-solve high-complexity models. WEIGHT_STRATEGIES maps
Surpass's weight_strategy names to these functions.
"""

from itertools import product

import numpy as np
from numpy import ndarray
from numpy.random import Generator


def is_dropout(gen: int, dropout_period: int) -> bool:
    """
    Whether a generation is a dropout generation (lambda forced to zero).

    Args:
        gen (int): the generation index.
        dropout_period (int): dropout every this many generations, t = 0 included (0 disables).

    Returns:
        bool: True on dropout generations.
    """
    return dropout_period > 0 and gen % dropout_period == 0


def active_index(gen: int, dropout_period: int) -> int:
    """
    The position of a non-dropout generation among the non-dropout generations (0 for the
    first), skipping the dropout generations before it.

    Args:
        gen (int): a non-dropout generation index.
        dropout_period (int): the dropout period (0 disables dropout).

    Returns:
        int: the 0-based position of `gen` among the non-dropout generations.
    """
    if dropout_period <= 0:
        return gen
    return gen - gen // dropout_period - 1


def compute_objective_weights(
    parents,
    gen:            int,
    n_objectives:   int,
    dropout_period: int,
    rng:            Generator,
) -> ndarray:
    """
    Objective weights lambda for one generation.

    On dropout generations (every dropout_period generations, t=0 included),
    simply return 0. Otherwise, derive weights by randomly choosing a frontier
    point based on how far it is from other frontier points in objective space.
    Find the nearest neighbors to define a hyperplane which informs lambda:
    loss + sum_k lambda_k complexity_k = const, followed by nonnegative-clipping.

    Args:
        parents (SoRPopulation): the current parent population; its frontier()
            supplies the candidate points and their objective vectors.
        gen (int): the current generation index.
        n_objectives (int): the number of complexity objectives.
        dropout_period (int): force lambda = 0 every this many generations (0 to
            disable dropout).
        rng (Generator): random source for the distance-weighted point pick.

    Returns:
        ndarray: (n_objectives,) nonnegative weights lambda (all-zero on dropout,
            or when the frontier is too small or degenerate).
    """
    # Dropout generations score on pure loss (zero complexity weighting)
    if is_dropout(gen, dropout_period):
        return np.zeros(n_objectives)

    # A hyperplane needs n_objectives + 1 points; return zero if the frontier is smaller
    frontier = parents.frontier()
    if len(frontier) < n_objectives + 1:
        return np.zeros(n_objectives)

    # Range-normalize the frontier objectives; skip degenerate (zero-range) axes
    objectives = frontier.objectives()                       # (n_frontier, n_objectives + 1)
    ranges = objectives.max(axis=0) - objectives.min(axis=0)
    active = ranges > 0
    if not active.any():
        return np.zeros(n_objectives)

    # Squared nearest-neighbor distance per frontier point
    normalized = objectives[:, active] / ranges[active]
    diff = normalized[:, None, :] - normalized[None, :, :]
    sq_distance = (diff * diff).sum(axis=2)
    np.fill_diagonal(sq_distance, np.inf)
    nearest_sq = sq_distance.min(axis=1)

    # If every nearest-neighbor distance is zero (degenerate), return zero weighting
    total = nearest_sq.sum()
    if not np.isfinite(total) or total <= 0.0:
        return np.zeros(n_objectives)

    # Distance-weighted random selection, then its nearest neighbors
    chosen = int(rng.choice(len(frontier), p=nearest_sq / total))
    neighbors = np.argsort(sq_distance[chosen])[:n_objectives]
    points = np.concatenate([[chosen], neighbors])

    # Solve the hyperplane for lambda, then clip to nonnegative
    plane, *_ = np.linalg.lstsq(objectives[points], np.ones(n_objectives + 1), rcond=None)
    if abs(plane[0]) < 1e-12:
        return np.zeros(n_objectives)
    return np.maximum(plane[1:] / plane[0], 0.0)


def compute_simplex_weights(
    parents,
    gen:            int,
    n_objectives:   int,
    dropout_period: int,
    rng:            Generator,
) -> ndarray:
    """
    Range-normalized random-simplex objective weights lambda for one generation.

    Same dropout schedule as compute_objective_weights. Otherwise draw w uniformly from the
    simplex over (loss, complexity_1..K) and scalarize the frontier-range-normalized
    objectives, sum_k w_k (f_k - min_k) / R_k. Dividing through by the loss weight gives
    lambda_k = (w_k / w_0) * (R_0 / R_k), where R_k is the frontier's range on objective k.

    Args:
        parents (SoRPopulation): the current parent population; its frontier() supplies
            the objective ranges.
        gen (int): the current generation index.
        n_objectives (int): the number of complexity objectives.
        dropout_period (int): force lambda = 0 every this many generations (0 to disable).
        rng (Generator): random source for the simplex draw.

    Returns:
        ndarray: (n_objectives,) nonnegative weights lambda (all-zero on dropout, when the
            frontier has no loss range; zero on complexity axes with no range).
    """
    if is_dropout(gen, dropout_period):
        return np.zeros(n_objectives)

    # The ranges set the scale; a frontier with no loss range has no tradeoff to scale
    frontier = parents.frontier()
    if len(frontier) < 2:
        return np.zeros(n_objectives)
    objectives = frontier.objectives()                       # (n_frontier, n_objectives + 1)
    ranges = objectives.max(axis=0) - objectives.min(axis=0)
    if ranges[0] <= 0:
        return np.zeros(n_objectives)

    # Uniform simplex draw, converted to the loss-coefficient-one form
    simplex = rng.dirichlet(np.ones(n_objectives + 1))
    weights = np.zeros(n_objectives)
    active = ranges[1:] > 0
    weights[active] = (simplex[1:][active] / max(simplex[0], 1e-300)) * (ranges[0] / ranges[1:][active])
    return weights


# Surpass weight_strategy name -> weight function (shared signature)
WEIGHT_STRATEGIES = {
    "adaptive": compute_objective_weights,
    "simplex":  compute_simplex_weights,
}


class FixedGridWeights:
    """
    Fixed schedule: cycle a log-spaced product grid of lambda vectors.

    Each complexity objective gets the same log-spaced axis of `points_per_axis` values in
    [low, high]; the grid is their product (points_per_axis ** n_objectives vectors). The
    vectors are visited in one fixed shuffled order (the same for every run), one per
    non-dropout generation, cycling when exhausted. The shuffle keeps the schedule fixed and
    non-adaptive without tying lambda to run progress (a sorted sweep would give the early
    generations only large lambda; row-major order would hold lambda_0 fixed for a whole row).

    Attributes:
    low, high        float    the lambda range (0 < low < high)
    points_per_axis  int      grid points per complexity objective
    n_objectives     int      the number of complexity objectives
    order_seed       int      seed of the fixed visiting order
    grid             ndarray  (points_per_axis ** n_objectives, n_objectives), in visiting order
    """

    def __init__(self, low: float, high: float, points_per_axis: int, n_objectives: int,
                 order_seed: int = 0):
        if not 0 < low < high:
            raise ValueError(f"need 0 < low < high, got low={low}, high={high}.")
        if points_per_axis < 1 or n_objectives < 1:
            raise ValueError("points_per_axis and n_objectives must be positive.")
        self.low, self.high = float(low), float(high)
        self.points_per_axis, self.n_objectives = int(points_per_axis), int(n_objectives)
        self.order_seed = int(order_seed)
        axis = np.logspace(np.log10(self.high), np.log10(self.low), self.points_per_axis)
        grid = np.array(list(product(axis, repeat=self.n_objectives)), dtype=np.float64)
        order = np.random.default_rng(self.order_seed).permutation(len(grid))
        self.grid = grid[order]

    def __call__(self, parents, gen, n_objectives, dropout_period, rng) -> ndarray:
        """lambda for one generation: zero on dropout, else the next grid vector."""
        if n_objectives != self.n_objectives:
            raise ValueError(f"grid built for {self.n_objectives} objectives, called with {n_objectives}.")
        if is_dropout(gen, dropout_period):
            return np.zeros(n_objectives)
        return self.grid[active_index(gen, dropout_period) % len(self.grid)].copy()

    def to_dict(self) -> dict:
        """JSON-ready description (recorded in meta.json)."""
        return {"kind": "fixed_grid", "low": self.low, "high": self.high,
                "points_per_axis": self.points_per_axis, "n_objectives": self.n_objectives,
                "n_grid": len(self.grid), "order_seed": self.order_seed}


class LogUniformWeights:
    """
    Random schedule: each lambda_k drawn independently and log-uniformly in [low, high] on
    every non-dropout generation.

    Attributes:
    low, high  float  the lambda range (0 < low < high)
    """

    def __init__(self, low: float, high: float):
        if not 0 < low < high:
            raise ValueError(f"need 0 < low < high, got low={low}, high={high}.")
        self.low, self.high = float(low), float(high)

    def __call__(self, parents, gen, n_objectives, dropout_period, rng) -> ndarray:
        """lambda for one generation: zero on dropout, else a log-uniform draw per objective."""
        if is_dropout(gen, dropout_period):
            return np.zeros(n_objectives)
        return 10.0 ** rng.uniform(np.log10(self.low), np.log10(self.high), size=n_objectives)

    def to_dict(self) -> dict:
        """JSON-ready description (recorded in meta.json)."""
        return {"kind": "log_uniform", "low": self.low, "high": self.high}


class ReplayWeights:
    """
    Replay a recorded lambda sequence in shuffled order (the shuffled-replay control).

    `lambdas` are the recorded lambda vectors of a source run's NON-dropout generations. They
    are permuted once by their own generator (seeded by shuffle_seed, independent of the search
    rng) and served one per non-dropout generation, cycling if the source run was shorter.
    Dropout generations stay at zero. The replay therefore keeps the distribution of the
    source's lambda and the positions of its dropout generations, while breaking the
    correspondence between each lambda and the population it was computed from.

    Attributes:
    lambdas       ndarray  (n_active, n_objectives) the shuffled sequence
    shuffle_seed  int      seed of the permutation
    source        str      where the sequence came from (recorded in meta.json)
    """

    def __init__(self, lambdas, shuffle_seed: int, source: str = ""):
        lambdas = np.asarray(lambdas, dtype=np.float64)
        if lambdas.ndim != 2 or len(lambdas) == 0:
            raise ValueError("lambdas must be a non-empty (n_active, n_objectives) array.")
        self.shuffle_seed = int(shuffle_seed)
        self.source = str(source)
        self.lambdas = lambdas[np.random.default_rng(self.shuffle_seed).permutation(len(lambdas))]

    @classmethod
    def from_history(cls, metadata, dropout_period: int, shuffle_seed: int, source: str = ""):
        """
        Build from a source run's per-generation history (training_metadata.csv): its
        lambda_<k> columns on the non-dropout generations.

        Args:
            metadata (DataFrame): the source history, with generation and lambda_<k> columns.
            dropout_period (int): the dropout period the source ran with.
            shuffle_seed (int): seed of the replay permutation.
            source (str): provenance recorded in meta.json.

        Returns:
            ReplayWeights: the replay strategy.

        Raises:
            ValueError: if the history has no lambda columns or no non-dropout generation.
        """
        columns = sorted((c for c in metadata.columns if c.startswith("lambda_")),
                         key=lambda c: int(c.split("_")[1]))
        if not columns:
            raise ValueError(f"no lambda_<k> columns in the source history {source!r}.")
        generations = metadata["generation"].to_numpy()
        active = np.array([not is_dropout(int(g), dropout_period) for g in generations], dtype=bool)
        return cls(metadata.loc[active, columns].to_numpy(dtype=np.float64), shuffle_seed, source)

    def __call__(self, parents, gen, n_objectives, dropout_period, rng) -> ndarray:
        """lambda for one generation: zero on dropout, else the next replayed vector."""
        if n_objectives != self.lambdas.shape[1]:
            raise ValueError(f"replay has {self.lambdas.shape[1]} objectives, called with {n_objectives}.")
        if is_dropout(gen, dropout_period):
            return np.zeros(n_objectives)
        return self.lambdas[active_index(gen, dropout_period) % len(self.lambdas)].copy()

    def to_dict(self) -> dict:
        """JSON-ready description (recorded in meta.json)."""
        return {"kind": "replay", "shuffle_seed": self.shuffle_seed, "source": self.source,
                "n_replayed": len(self.lambdas), "n_objectives": int(self.lambdas.shape[1])}


def describe_weight_strategy(strategy) -> str | dict:
    """
    JSON-ready description of a Surpass weight_strategy: the name of a registered strategy,
    else the strategy object's to_dict() (its class name when it has none).

    Args:
        strategy (str | callable): a WEIGHT_STRATEGIES key or a strategy object.

    Returns:
        str | dict: the description.
    """
    if isinstance(strategy, str):
        return strategy
    to_dict = getattr(strategy, "to_dict", None)
    return to_dict() if callable(to_dict) else {"kind": type(strategy).__name__}
