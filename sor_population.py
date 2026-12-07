"""
Population of sum-of-rules models with loss/complexity objectives and
NSGA-II operations: frontier rank, frontier extraction, elitism
selection, support deduplication, rank truncation, and the active-rule union.
"""

import numpy as np
from numpy import ndarray
from numpy.random import Generator


def nondominated_sort(objectives: ndarray) -> ndarray:
    """
    Per-row Pareto-front rank (0 = nondominated).

    Args:
        objectives (ndarray): (N, K) objective matrix (all minimized).

    Returns:
        ndarray: (N,) int64 front rank per row.
    """
    # Check if degenerate population
    n_pop = objectives.shape[0]
    if n_pop == 0:
        return np.empty(0, dtype=np.int64)

    # Compute domination
    dominates = (np.all(objectives[:, None, :] <= objectives[None, :, :], axis=2)
                 & np.any(objectives[:, None, :] < objectives[None, :, :], axis=2))
    dominated_by_count = dominates.sum(axis=0)
    dominated_sets = [np.where(dominates[i])[0] for i in range(n_pop)]
    
    # Compute frontier ranks
    ranks = np.empty(n_pop, dtype=np.int64)
    front = list(np.where(dominated_by_count == 0)[0])
    rank = 0
    while front:
        ranks[front] = rank
        next_front = []
        for i in front:
            dominated = dominated_sets[i]
            dominated_by_count[dominated] -= 1
            next_front.extend(dominated[dominated_by_count[dominated] == 0].tolist())
        front = next_front
        rank += 1
    return ranks


def crowding_distance(objectives: ndarray) -> ndarray:
    """
    NSGA-II crowding distance for one nondomination front.

    For each objective: models are sorted by objective value; the models with
    largest/smallest value are assigned +inf distance; every interior point
    accumulates the distance between its neighbors normalized by the objective's
    range; the per-objective contributions are summed.

    Args:
        objectives (ndarray): the front's (n, M) objective matrix
            (orientation-agnostic).

    Returns:
        ndarray: (n,) crowding distance per point (+inf at each objective's extrema).
    """
    objectives = np.asarray(objectives, dtype=np.float64)
    n = objectives.shape[0]
    
    # Check for degenerate population
    if n <= 2:
        return np.full(n, np.inf)
    
    # Per-objective sort
    order = np.argsort(objectives, axis=0, kind="stable")
    sorted_obj = np.take_along_axis(objectives, order, axis=0)
    
    # Per-objective range
    span = sorted_obj[-1] - sorted_obj[0]
    span[span <= 0.0] = np.inf              # degenerate -> normalized gaps -> 0
    
    # Get distances between neighbors
    gaps = np.empty_like(objectives)
    gaps[1:-1] = (sorted_obj[2:] - sorted_obj[:-2]) / span
    gaps[0] = gaps[-1] = np.inf
    distance = np.zeros(n, dtype=np.float64)
    
    # Sum the distances
    np.add.at(distance, order, gaps)
    return distance


class SoRPopulation:
    """
    List of SumOfRules with parallel loss and complexity arrays.

    Attributes:
    models       list      the SumOfRules
    loss         ndarray   (P,) per-model loss
    complexity   ndarray   (P, n_objectives) per-model complexity
    """

    def __init__(self, models: list, loss: ndarray, complexity: ndarray):
        """
        Args:
            models (list): the SumOfRules.
            loss (ndarray): (P,) per-model loss.
            complexity (ndarray): (P, n_objectives) per-model complexity.
        """
        self.models = list(models)
        self.loss = np.asarray(loss, dtype=np.float64)
        self.complexity = np.asarray(complexity, dtype=np.float64)
        
        # Lazy caches avoid complicated evaluation calls during intermediary transforms
        self._front_ranks: ndarray | None = None
        self._objectives: ndarray | None = None

    @classmethod
    def empty(cls, n_objectives: int):
        """
        Build an empty population.

        Args:
            n_objectives (int): number of complexity objectives.

        Returns:
            SoRPopulation: an empty population.
        """
        return cls([], np.empty(0), np.empty((0, n_objectives)))

    def __len__(self) -> int:
        """Return the number of models."""
        return len(self.models)

    def __iter__(self):
        """Iterate over the models."""
        return iter(self.models)

    def __getitem__(self, idx):
        """
        Sub-population by int, bool mask, or int array.

        Args:
            idx: an int, bool mask, or int array selecting models.

        Returns:
            SoRPopulation: the selected sub-population.
        """
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.where(idx)[0]
        idx = np.atleast_1d(idx)
        return SoRPopulation([self.models[int(i)] for i in idx],
                             self.loss[idx], self.complexity[idx])

    # ----- objective views -----

    def objectives(self) -> ndarray:
        """
        (P, 1 + n_objectives) matrix [loss | complexity...], computed once and cached.

        Returns:
            ndarray: (P, 1 + n_objectives) objective matrix.
        """
        if self._objectives is None:
            self._objectives = np.column_stack([self.loss, self.complexity])
        return self._objectives

    def front_ranks(self) -> ndarray:
        """
        Per-model frontier rank, computed once and cached.

        Returns:
            ndarray: (P,) int64 front rank per model.
        """
        if self._front_ranks is None:
            self._front_ranks = nondominated_sort(self.objectives())
        return self._front_ranks

    def frontier(self):
        """Return the nondominated (rank-0) sub-population."""
        if len(self) == 0:
            return self
        return self[self.front_ranks() == 0]

    def select_by_rank(self, max_rank_exclusive: float):
        """
        Sub-population of models with frontier rank < max_rank_exclusive (elitism).

        Args:
            max_rank_exclusive (float): the exclusive front-rank cutoff.

        Returns:
            SoRPopulation: the selected models.
        """
        if max_rank_exclusive <= 0 or len(self) == 0:
            return SoRPopulation.empty(self.complexity.shape[1])
        return self[self.front_ranks() < max_rank_exclusive]

    # ----- combination / pruning -----

    def merge(self, other):
        """
        Concatenate this population with another.

        Args:
            other (SoRPopulation): the population to append.

        Returns:
            SoRPopulation: the concatenated population.
        """
        return SoRPopulation(self.models + other.models,
                             np.concatenate([self.loss, other.loss]),
                             np.concatenate([self.complexity, other.complexity], axis=0))

    def dedup_sor_by_support(self):
        """Keep the first model of each distinct active support (set of rules)."""
        if len(self) == 0:
            return self
        seen, keep = set(), []
        for idx, model in enumerate(self.models):
            support = frozenset(model.rules)
            if support not in seen:
                seen.add(support)
                keep.append(idx)
        return self if len(keep) == len(self) else self[np.asarray(keep, dtype=np.int64)]

    def dedup_rule_by_signature(self, rule_pop):
        """
        Keep the first model of each distinct rule-signature set.

        Args:
            rule_pop (RulePopulation): supplies rule_signature for each rule.

        Returns:
            SoRPopulation: the deduplicated population (self when already distinct).
        """
        if len(self) == 0:
            return self
        seen, keep = set(), []
        for idx, model in enumerate(self.models):
            key = frozenset(rule_pop.rule_signature(rule) for rule in model.rules)
            if key not in seen:
                seen.add(key)
                keep.append(idx)
        return self if len(keep) == len(self) else self[np.asarray(keep, dtype=np.int64)]

    @staticmethod
    def dedup_sor_activation(models: list, rule_pop) -> list:
        """
        Collapse activation-equivalent models in a raw (unscored) list.

        Same signature key as dedup_rule_by_signature, but over a plain list of
        SumOfRules. Zero-coefficient rules are dropped first and empty models are
        removed.

        Args:
            models (list): the SumOfRules to deduplicate.
            rule_pop (RulePopulation): supplies rule_signature for each rule.

        Returns:
            list: the kept models (first of each distinct signature key).
        """
        seen, kept = set(), []
        for model in models:
            model = model.drop_zero_coefficient_rules()
            if not model.rules:
                continue
            key = frozenset(rule_pop.rule_signature(rule) for rule in model.rules)
            if key not in seen:
                seen.add(key)
                kept.append(model)
        return kept

    def truncate(self, k: int, rng: Generator):
        """
        Keep the top k by NSGA-II environmental selection: whole
        nondomination fronts are kept while they fit, then the splitting front is
        filled by DESCENDING crowding distance.
        Equal crowding distances are broken at random via rng.

        Args:
            k (int): the number of models to keep.
            rng (Generator): random source for crowding-distance tie-breaks.

        Returns:
            SoRPopulation: the top-k sub-population.
        """
        # Check for degeneracy
        if len(self) <= k:
            return self
        
        # Truncate by frontier rank
        ranks = self.front_ranks()
        objectives = self.objectives()
        keep: list = []
        for rank in range(int(ranks.max()) + 1):
            front = np.where(ranks == rank)[0]
            if len(keep) + len(front) <= k:
                keep.extend(front.tolist())
            else:
                # Break ties by crowding distnace first, then random second
                distance = crowding_distance(objectives[front])
                order = np.lexsort((rng.random(len(front)), -distance))
                keep.extend(front[order[: k - len(keep)]].tolist())
                break
        return self[np.asarray(keep, dtype=np.int64)]

    def active_rules(self) -> list:
        """
        Deduplicated union of rules active in any model.

        Returns:
            list: the distinct Rule objects used by any model.
        """
        seen, out = set(), []
        for model in self.models:
            for rule in model.rules:
                if rule not in seen:
                    seen.add(rule)
                    out.append(rule)
        return out
