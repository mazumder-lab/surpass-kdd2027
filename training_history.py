"""
Per-generation training history.

Records run statistics and per-generation frontier snapshots. Scalar
per-generation fields are collected column-wise, so to_dict() feeds
pandas.DataFrame directly. The variable-length artifact -- the Pareto front's
objective vectors -- is kept as a per-generation list of arrays.
"""

import time

import numpy as np


class TrainingHistory:
    """
    Per-generation run statistics and frontier snapshots.

    Scalar per-generation fields are collected column-wise, so to_dict() is
    directly consumable by pandas.DataFrame. The frontier's objective vectors are
    kept as a per-generation list of arrays (front_objectives).

    Attributes:
    n_objectives      int     number of complexity objectives
    front_objectives  list    per generation, (n_front, 1 + n_objectives) frontier
                              objectives (column 0 loss, the rest complexity)
    weights           list    per generation, the (n_objectives,) objective weights lambda
                              (exported as scalar columns lambda_0 .. lambda_{K-1})
    verbose           bool    whether to print the per-generation log
    """

    # RuleReoptimize.pop_stats() key -> scalar field
    _REOPT_FIELDS = {"n_calls": "n_reopt_calls", "n_slots": "n_reopt_slots",
                     "n_slots_catg": "n_reopt_slots_catg",
                     "n_slot_triggers": "n_reopt_slot_triggers",
                     "n_slot_triggers_catg": "n_reopt_slot_triggers_catg",
                     "n_rule_triggers": "n_reopt_rule_triggers", "n_guard": "n_reopt_guard"}
    _SCALAR_FIELDS = ("generation", "time", "n_merged", "n_nondominated", "n_rules",
                      *_REOPT_FIELDS.values())

    def __init__(self, n_objectives: int, verbose: bool = False):
        """
        Args:
            n_objectives (int): the number of complexity objectives.
            verbose (bool): whether to print the per-generation log header and rows.
        """
        self.n_objectives = int(n_objectives)
        self._scalars: dict = {field: [] for field in self._SCALAR_FIELDS}
        self.front_objectives: list = []       # each (n_front, 1 + n_objectives)
        self.weights: list = []                # each (n_objectives,)
        self.verbose = bool(verbose)
        if self.verbose:
            print(f"{'Gen':>5} | {'Time':>8} | {'Merged':>7} | {'NonDom':>7} | {'Rules':>6}")

    def record(
        self,
        gen:         int,
        sor_pop,
        rule_pop,
        start_time:  float,
        n_merged:    int,
        reopt_stats: dict | None = None,
        weights:     np.ndarray | None = None,
    ) -> None:
        """
        Append one generation's snapshot.

        Args:
            gen (int): the generation index.
            sor_pop: the surviving population this generation (a SoRPopulation).
            rule_pop: the current rule pool (a RulePopulation).
            start_time (float): perf_counter timestamp at the start of fit.
            n_merged (int): number of models merged before truncation this generation.
            reopt_stats (dict | None): this generation's RuleReoptimize.pop_stats()
                counters; missing counters are recorded as 0.
            weights (ndarray | None): this generation's (n_objectives,) objective weights
                lambda; None is recorded as NaN.
        """
        elapsed = time.perf_counter() - start_time
        if len(sor_pop) > 0:
            front_mask = sor_pop.front_ranks() == 0
            self.front_objectives.append(sor_pop.objectives()[front_mask].copy())
            n_nondominated = int(front_mask.sum())
        else:
            self.front_objectives.append(np.empty((0, 1 + self.n_objectives)))
            n_nondominated = 0

        values = (gen, elapsed, n_merged, n_nondominated, len(rule_pop))
        reopt_stats = reopt_stats or {}
        values += tuple(int(reopt_stats.get(key, 0)) for key in self._REOPT_FIELDS)
        for field, value in zip(self._SCALAR_FIELDS, values):
            self._scalars[field].append(value)
        self.weights.append(np.full(self.n_objectives, np.nan) if weights is None
                            else np.asarray(weights, dtype=np.float64).copy())
        if self.verbose:
            print(f"{gen:>5} | {elapsed:>8.2f} | {n_merged:>7} | "
                  f"{n_nondominated:>7} | {len(rule_pop):>6}")

    def print_done(
        self,
        elapsed:        float,
        n_merged:       int,
        n_nondominated: int,
        n_rules:        int,
    ) -> None:
        """
        Print a final 'DONE' row in the per-generation log's column format, once
        finalization concludes. Fields mirror the live log but are measured on the final
        population: n_merged is the number of final individuals, n_nondominated the
        Pareto count relative to the full finalize dataset, and n_rules the distinct
        rules in the final population.

        Args:
            elapsed (float): total wall-clock time of the run, in seconds.
            n_merged (int): number of individuals in the final population.
            n_nondominated (int): Pareto count on the full finalize dataset.
            n_rules (int): distinct rules in the final population.
        """
        if not self.verbose:
            return
        print(f"{'DONE':>5} | {elapsed:>8.2f} | {n_merged:>7} | "
              f"{n_nondominated:>7} | {n_rules:>6}")

    def __len__(self) -> int:
        """Return the number of recorded generations."""
        return len(self._scalars["generation"])

    def to_dict(self) -> dict:
        """
        Scalar per-generation fields as a dict of equal-length numpy arrays, ready
        for pandas.DataFrame(history.to_dict()).

        Returns:
            dict: {field -> (n_generations,) array} for each scalar field.
        """
        table = {field: np.asarray(values) for field, values in self._scalars.items()}
        weights = np.asarray(self.weights, dtype=np.float64).reshape(len(self), self.n_objectives)
        for k in range(self.n_objectives):
            table[f"lambda_{k}"] = weights[:, k]
        return table

    def records(self) -> list:
        """
        Scalar fields as a row-oriented list of dicts (also DataFrame-ready).

        Returns:
            list: one dict per recorded generation, keyed by the scalar field names.
        """
        table = self.to_dict()
        return [{key: column[i].item() for key, column in table.items()} for i in range(len(self))]
