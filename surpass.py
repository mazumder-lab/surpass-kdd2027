"""
Each iteration/generation runs DFO on existing SoR models to obtain offspring
SoR models. Elite offspring are reoptimized via RuleReoptimize. Then,
the non-elite offspring, reoptimized elite offspring, and elite parents are merged
and truncated by NSGA-II frontier rank.

When subsampling, a fresh training subsample is drawn every generation; the
parents are re-solved on it because fitness is subsample-dependent. The
rule-apply cache and the data-dependent complexity penalties (RulePopulation)
are rebuilt. After the last generation, all models are re-solved on the full
training data.

When not subsampling (full-data mode, subsample_size >= n): the single sample
is fixed for the whole run, so parents are never re-solved across generations.
"""

import time
from collections.abc import Callable

import numpy as np
from numpy import ndarray
from numpy.random import Generator

from sor import SumOfRules
from loss_functions import Loss
from complexity import Complexity
from rule_population import RulePopulation
from sor_population import SoRPopulation
from dfo import DFO
from rule_reoptimize import RuleReoptimize
from population_initializer import PopulationInitializer, RandomInitializer
from training_history import TrainingHistory
from feature_encoding import encode_features, relabel_models
from objective_weights import WEIGHT_STRATEGIES


class Surpass:
    """
    Multi-objective genetic algorithm for training sum-of-rules models.

    Attributes:
    frontier_   SoRPopulation   the final nondominated (rank-0) models
    parents_    SoRPopulation   the full final population (category-relabeled)
    rule_pop_   RulePopulation  the rule pool at the end of the run
    history_    TrainingHistory the per-generation training history
    """

    def __init__(
        self,
        loss:                     Loss,
        complex_objs:             list,
        max_rules_per_model:      int = 16,
        max_splits_per_rule:      int = 5,
        max_catg_per_split:       int = 32,
        alpha:                    float = 0.001,
        population_size:          int = 50,
        n_generations:            int = 100,
        mutation_elite_rank:      int = 1,
        parent_elite_rank:        int = -1,
        objective_dropout_period: int = 20,
        weight_strategy:          str | Callable = "simplex",
        subsample_size:           int = 8192,
        binning:                  int = 256,
        dfo_max_iter:             int = 1000,
        dfo_lipschitz:            str = "power",
        initializer:              PopulationInitializer | None = None,
        timeout:                  float = float("inf"),
        verbose:                  bool = True,
        rng:                      Generator | None = None,
    ):
        """
        Configure the GA.

        Args:
            loss (Loss): Loss instance, e.g. LinearRegression or LogisticRegression.
            complex_objs (list): the Complexity objectives to minimize alongside loss.
            max_rules_per_model (int): cap on rules per model.
            max_splits_per_rule (int): cap on splits per rule.
            max_catg_per_split (int): cap on cardinality of categorical split valid sets.
            alpha (float): ridge coefficient on the rule coefficients.
            population_size (int): number of models kept each generation from truncation.
            n_generations (int): number of generations.
            mutation_elite_rank (int): front-rank cutoff for the reoptimized offspring (-1 means all).
            parent_elite_rank (int): front-rank cutoff for surviving parents (-1 means all).
            objective_dropout_period (int): force the objective weights to zero
                every this many generations, including the first generation.
            weight_strategy (str | callable): how each generation's objective weights are
                chosen: a key of objective_weights.WEIGHT_STRATEGIES -- "simplex" or "adaptive" --
                or a strategy object called as (parents, gen, n_objectives, dropout_period, rng) -> lambda
                (e.g. objective_weights.FixedGridWeights).
            subsample_size (int): per-generation subsample size; full-data mode
                kicks in when this is >= n. None or inf forces full-data mode.
            binning (int): max bins per continuous feature.
            dfo_max_iter (int): DFO iteration cap.
            dfo_lipschitz (str): how DFO computes its Lipschitz constant, one of
                loss_functions.LIPSCHITZ_METHODS: "power" (the 10-step power-method estimate;
                default) or "eigvalsh" (exact largest eigenvalue).
            initializer (PopulationInitializer | None): initial-population builder
                (RandomInitializer if None).
            timeout (float): wall-clock budget in seconds; fit stops after the
                generation that crosses it. Default infinite.
            verbose (bool): whether to print per-generation progress.
            rng (Generator | None): random source (a fresh default_rng if None).
        """
        self.loss = loss
        self.complex_objs: list[Complexity] = list(complex_objs)
        self.n_objectives = len(self.complex_objs)
        self.max_rules_per_model = int(max_rules_per_model)
        self.max_splits_per_rule = int(max_splits_per_rule)
        self.max_catg_per_split = int(max_catg_per_split)
        self.alpha = float(alpha)
        self.population_size = int(population_size)
        self.n_generations = int(n_generations)
        self.mutation_elite_rank = np.inf if mutation_elite_rank == -1 else int(mutation_elite_rank)
        self.parent_elite_rank = np.inf if parent_elite_rank == -1 else int(parent_elite_rank)
        self.objective_dropout_period = int(objective_dropout_period)
        if isinstance(weight_strategy, str):
            if weight_strategy not in WEIGHT_STRATEGIES:
                raise ValueError(f"unknown weight_strategy {weight_strategy!r}; "
                                 f"choose from {tuple(WEIGHT_STRATEGIES)}.")
            self._weight_fn = WEIGHT_STRATEGIES[weight_strategy]
        elif callable(weight_strategy):
            self._weight_fn = weight_strategy
        else:
            raise TypeError(f"weight_strategy must be a name or a callable, got {weight_strategy!r}.")
        self.weight_strategy = weight_strategy
        self.subsample_size = (float("inf")
                               if subsample_size is None or subsample_size == float("inf")
                               else int(subsample_size))
        self.binning = int(binning)
        self.dfo_max_iter = int(dfo_max_iter)
        self.dfo_lipschitz = str(dfo_lipschitz)
        self.initializer = initializer if initializer is not None else RandomInitializer()
        self.timeout = float(timeout)
        self.verbose = bool(verbose)
        self.rng = rng if rng is not None else np.random.default_rng()

        self.dfo = DFO(sparsity_cap=self.max_rules_per_model, max_iter=self.dfo_max_iter,
                       lipschitz=self.dfo_lipschitz,
                       rng=np.random.default_rng(self.rng.integers(1 << 63)))
        self.category_maps_: dict = {}

    # ----- public API -----

    def fit(self, X, y, feature_kinds=None):
        """
        Run the genetic algorithm.

        Args:
            X: pandas DataFrame or 2D array-like of raw features.
            y: target vector.
            feature_kinds (list | None): per-column "continuous"/"categorical", or
                None to infer (numeric -> continuous, else categorical).

        Returns:
            Surpass: self, with frontier_, parents_, rule_pop_, and history_ set.
        """
        # Encode the raw inputs to the code matrix the algorithm operates on
        start_time = time.perf_counter()
        self.X, kinds, self.category_maps_ = encode_features(X, feature_kinds)
        self.y = np.asarray(y, dtype=np.float64)
        self.n, self.p = self.X.shape

        # Initialize the rule pool, reoptimizer, and history log
        self.rule_pop = RulePopulation(self.X, self.complex_objs, kinds, self.binning)
        self.reoptimizer = RuleReoptimize(self.loss, self.rule_pop,
                                          self.max_splits_per_rule, self.max_catg_per_split,
                                          alpha=self.alpha, rng=self.rng)
        history = TrainingHistory(self.n_objectives, self.verbose)

        # Subsampling: the actual per-generation sample size (capped at n). Full-data
        # mode installs the fixed sample once, before the loop.
        true_subsize = min(self.subsample_size, self.n)
        self._full_data_mode = self.subsample_size >= self.n
        if self._full_data_mode:
            self._subsample(true_subsize)

        # Main loop
        parents = None
        for gen in range(self.n_generations):

            # Subsample, if needed
            if not self._full_data_mode:
                self._subsample(true_subsize)
                if parents is not None:
                    parents = self._score_population(parents.models)

            # Initialize SoR population
            if parents is None:
                parents = self._score_population(self.initializer.build(self))

            # Compute the objective weights applied to the complexity objectives
            weights = self._weight_fn(parents, gen, self.n_objectives,
                                      self.objective_dropout_period, self.rng)

            # Produce offspring via DFO on each parent (crossover)
            offspring = self._dfo_offspring(parents, weights)

            # Get elite offspring and reoptimize them
            offspring_ranks = offspring.front_ranks()
            elite = offspring[offspring_ranks < self.mutation_elite_rank]
            non_elite = offspring[offspring_ranks >= self.mutation_elite_rank]
            reoptimized = self._reoptimize_elite(elite, weights)

            # Get elite parents
            elite_parents = parents.select_by_rank(self.parent_elite_rank)

            # Merge, deduplicate, and truncate to the next generation of parents
            merged = non_elite.merge(reoptimized).merge(elite_parents).dedup_rule_by_signature(self.rule_pop)
            parents = merged.truncate(self.population_size, self.rng)

            # Prune rules that are not active in any surviving SoR model
            survivors = parents.active_rules()
            if survivors:
                self.rule_pop.prune_rules(survivors)

            # Log the training history
            history.record(gen, parents, self.rule_pop, start_time, len(merged),
                           reopt_stats=self.reoptimizer.pop_stats(), weights=weights)

            # Check for timeout
            if time.perf_counter() - start_time > self.timeout:
                break

        # Cleanup after the last generation (subsample mode refits on full data in _finalize)
        self.rule_pop_ = self.rule_pop
        self.history_ = history
        self.parents_, self.frontier_ = self._finalize(parents)
        if self.verbose:
            self.history_.print_done(
                time.perf_counter() - start_time,
                len(self.parents_), len(self.frontier_),
                len(self.parents_.active_rules()))
        return self

    # ----- subsample -----

    def _subsample(self, true_subsize: int) -> None:
        """
        Draw a fresh subsample of the given size (all n rows when it is >= n) and
        recompute every cached value that depends on the subsample.

        Args:
            true_subsize (int): the subsample size.
        """
        sub_idx = (np.arange(self.n) if true_subsize >= self.n
                   else np.sort(self.rng.choice(self.n, size=true_subsize, replace=False)))
        self._y_sub = self.y[sub_idx]
        self.rule_pop.set_active_sample(sub_idx)
        self.rule_pop.refresh_dynamic_penalties()
        self.reoptimizer.set_active(sub_idx, self.y)

    # ----- refit + score (RefitOnSupport over each model's fixed rule list) -----

    def _score_population(
        self,
        models:     list,
        reuse_from: SoRPopulation | None = None,
    ) -> SoRPopulation:
        """
        Refit each model's coefficients on the active sample and score it.

        Empty models are dropped. Models whose support set matches a parent support
        (``reuse_from``) copy the parent fit directly. Remaining model are fitted
        together via loss.batched_refit.

        Args:
            models (list): the SumOfRules to (re)score.
            reuse_from (SoRPopulation | None): a population scored on the same
                subsample whose fits may be reused by matching support.

        Returns:
            SoRPopulation: the refitted, scored models (empties dropped).
        """
        # Drop empty models
        nonempty = [model for model in models if len(model.rules) > 0]
        if not nonempty:
            return SoRPopulation.empty(self.n_objectives)

        # Identify reusable fits by support set
        reuse_by_support: dict = {}
        if reuse_from is not None:
            for idx, model in enumerate(reuse_from.models):
                reuse_by_support.setdefault(
                    frozenset(model.rules),
                    (model, reuse_from.loss[idx], reuse_from.complexity[idx]))

        # Reuse fits wherever the support matches; collect the misses to refit
        fitted: list = [None] * len(nonempty)
        complexities: list = [None] * len(nonempty)
        losses = np.empty(len(nonempty), dtype=np.float64)
        miss_idxs = []
        for k, model in enumerate(nonempty):
            cached = reuse_by_support.get(frozenset(model.rules))
            if cached is None:
                miss_idxs.append(k)
            else:
                fitted[k], losses[k], complexities[k] = cached

        # Refit the misses together over one pooled apply matrix
        if miss_idxs:
            miss_models = [nonempty[k] for k in miss_idxs]

            # Get the rule activations
            pool_rules = list(dict.fromkeys(rule for model in miss_models
                                            for rule in model.rules))
            self.rule_pop.add_new_rules(pool_rules)
            design = self.rule_pop.apply_columns(pool_rules)
            column_of = {rule: col for col, rule in enumerate(pool_rules)}

            # Get the supports and current coefficients of the models
            supports = [np.fromiter((column_of[rule] for rule in model.rules),
                                    dtype=np.intp, count=len(model.rules))
                        for model in miss_models]
            warm_coefs = [(model.coef, model.intercept) for model in miss_models]

            # Refit
            coefs, intercepts, miss_losses = self.loss.batched_refit(
                design, self._y_sub, supports, warm_coefs=warm_coefs, alpha=self.alpha)

            # Construct fitted SoR objects
            for j, k in enumerate(miss_idxs):
                model = miss_models[j]
                pool_idxs = self.rule_pop.indices_for(model.rules)
                complexities[k] = self.rule_pop.complex_penalties[:, pool_idxs].sum(axis=1)
                fitted[k] = SumOfRules(model.rules, coefs[j], intercepts[j], loss=self.loss)
                losses[k] = miss_losses[j]

        return SoRPopulation(fitted, losses, np.asarray(complexities))

    # ----- DFO crossover / RuleReoptimize mutation -----

    def _dfo_offspring(self, parents: SoRPopulation, objective_weights: ndarray) -> SoRPopulation:
        """
        One offspring per parent via DFO over the active rule set, then
        refit and score the deduplicated offspring.

        Args:
            parents (SoRPopulation): the current parents (seed the DFO columns).
            objective_weights (ndarray): (n_objectives,) lambda for the rule penalties.

        Returns:
            SoRPopulation: the scored, deduplicated offspring.
        """
        # Get the rules that are active in the parent SoR models
        search_rules = parents.active_rules()
        if not search_rules:
            return SoRPopulation.empty(self.n_objectives)
        self.rule_pop.add_new_rules(search_rules)

        # Design matrix and per-rule penalties
        design = self.rule_pop.apply_columns(search_rules, dtype=np.float64)
        pool_idxs = self.rule_pop.indices_for(search_rules)
        rule_weights = objective_weights @ self.rule_pop.complex_penalties[:, pool_idxs]

        # Initialize DFO columns using parents' coefficients
        rule_to_col = {rule: col for col, rule in enumerate(search_rules)}
        init_coef = np.zeros((len(search_rules), len(parents)), dtype=np.float64)
        init_intercept = np.empty(len(parents), dtype=np.float64)
        for parent_idx, model in enumerate(parents.models):
            init_intercept[parent_idx] = model.intercept
            for rule, coef in zip(model.rules, model.coef):
                init_coef[rule_to_col[rule], parent_idx] = coef

        # Run DFO descent
        coef, intercept = self.dfo.run(self.loss, design, self._y_sub, self.alpha,
                                       rule_weights, init_coef, init_intercept)

        # Convert into SoR models
        offspring = []
        for parent_idx in range(len(parents)):
            support = np.nonzero(coef[:, parent_idx])[0]
            if support.size:
                offspring.append(SumOfRules([search_rules[i] for i in support],
                                            coef[support, parent_idx],
                                            intercept[parent_idx], loss=self.loss))

        # Deduplicate and score the offspring
        deduped = SoRPopulation.dedup_sor_activation(offspring, self.rule_pop)
        return self._score_population(deduped, reuse_from=parents)

    def _reoptimize_elite(self, elite: SoRPopulation, objective_weights: ndarray) -> SoRPopulation:
        """
        Reoptimize one random rule of each elite offspring, then refit and score.

        Args:
            elite (SoRPopulation): the elite offspring to reoptimize.
            objective_weights (ndarray): (n_objectives,) lambda for the reoptimizer.

        Returns:
            SoRPopulation: the scored, deduplicated reoptimized models.
        """
        # Reoptimize the elite offspring
        mutated = []
        for model in elite.models:
            rule_idx = int(self.rng.integers(0, len(model.rules)))
            design = self.rule_pop.apply_columns(model.rules)
            mutated.append(self.reoptimizer.reoptimize(rule_idx, model, design, objective_weights))

        # Deduplicate and score the offspring
        deduped = SoRPopulation.dedup_sor_activation(mutated, self.rule_pop)
        return self._score_population(deduped)

    # ----- end-of-run reconciliation -----

    def _finalize(self, parents: SoRPopulation) -> tuple:
        """
        Refit the final SoR population against the full training data.
        Full-data mode: parents already carry full-data fits.
        Subsample mode: refit every final model on the full training data.

        Additionally, relabel categorical codes back to the original categories.

        Args:
            parents (SoRPopulation): the final parent population.

        Returns:
            tuple: (final_population SoRPopulation,
                    final_frontier SoRPopulation), both category-relabeled.
        """
        # Refit
        if len(parents) == 0:
            return parents, parents
        if self._full_data_mode:
            final = parents
        else:
            self._y_sub = self.y
            self.rule_pop.set_active_sample(None)
            self.rule_pop.refresh_dynamic_penalties()
            final = self._score_population(parents.models)

        # Relabel categorical codes back to original labels
        relabeled = relabel_models(final.models, self.category_maps_, self.loss)
        final = SoRPopulation(relabeled, final.loss, final.complexity)
        return final, final.frontier()
