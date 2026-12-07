"""
Deduplicated rule pool with precomputed bins, cached complexity penalties, and
a per-subsample rule-application cache.

Tracks the per-feature quantile bins (continuous), category codes (categorical),
and the (n_samples, n_features) bin_idx table that BestSplit aggregates over.
``complex_penalties`` (n_objectives, n_rules) caches each rule's complexity.

The active sample also fixes each rule's (n_active,) apply column, so the
pool caches those columns and serves design matrices via apply_columns. The
cache is reset whenever set_active_sample installs a new sample, and prune_rules
evicts columns for dropped rules.
"""

import numpy as np
from numpy import ndarray

from rule import KIND_CONTINUOUS
from complexity import Complexity


class RulePopulation:
    """
    Set-valued rule pool keyed by canonical Rule. Categorical features must be
    non-negative integer codes (the code is the histogram bin index).

    Attributes:
    X                   ndarray   the (n_samples, n_features) design matrix
    n_samples           int       number of samples
    n_features          int       number of features
    complex_objs        list      the Complexity objectives
    feature_kinds       ndarray   per-feature KIND_CONTINUOUS / KIND_CATEGORICAL
    bin_edges           list      per continuous feature, its sorted cut points
    n_bins_per_feature  ndarray   per-feature bin count
    bin_idx             ndarray   (n_samples, n_features) per-sample bin index
    rules               list      the pooled Rule objects
    complex_penalties   ndarray   (n_objectives, n_rules) cached complexity penalties
    """

    def __init__(
        self,
        X:             ndarray,
        complex_objs:  list,
        feature_kinds: ndarray,
        n_bins:        int = 256,
    ):
        """
        Build the pool's bins and empty rule set.

        Args:
            X (ndarray): the (n_samples, n_features) design matrix.
            complex_objs (list): the Complexity objectives to cache penalties for.
            feature_kinds (ndarray): per-feature KIND_CONTINUOUS / KIND_CATEGORICAL.
            n_bins (int): max bins per continuous feature.

        Raises:
            ValueError: if feature_kinds does not have one entry per feature.
        """
        # Store attributes
        self.X = X
        self.n_samples, self.n_features = X.shape
        self.complex_objs: list[Complexity] = list(complex_objs)
        self.feature_kinds = np.asarray(feature_kinds, dtype=np.int8)
        if self.feature_kinds.shape != (self.n_features,):
            raise ValueError(
                f"feature_kinds must have one entry per feature: expected "
                f"{self.n_features}, got {self.feature_kinds.shape}.")
        
        # Mark which complexity objectives are data-dependent and thus require updating
        # dependent on the per-generation subsample
        self._is_dynamic = np.array([obj.is_data_dependent for obj in self.complex_objs],
                                    dtype=bool)

        # Build bins
        self.bin_edges, self.n_bins_per_feature, self.bin_idx = self._build_bins(n_bins)

        # Initialize caches
        self.rules: list = []
        self._index: dict = {}
        self.complex_penalties = np.zeros((len(self.complex_objs), 0), dtype=np.float64)
        self._sample_X: ndarray | None = None     # active sample for complexity + apply
        self._apply_cache: dict = {}              # rule -> (n_active,) bool column

    def __len__(self) -> int:
        """Return the number of rules in the pool."""
        return len(self.rules)

    # ----- bins -----

    def _build_bins(self, n_bins: int) -> tuple:
        """
        Build the per-feature bins: quantile cuts (continuous) or category codes
        (categorical).

        Args:
            n_bins (int): max bins per continuous feature.

        Returns:
            tuple: (bin_edges list,
                    n_bins_per_feature (n_features,) int32,
                    bin_idx (n_samples, n_features) per-sample bin index).
        """
        # Create continuous feature bins and record the number of bins per feature
        bin_edges: list = [None] * self.n_features
        n_bins_per_feature = np.empty(self.n_features, dtype=np.int32)
        for feature in range(self.n_features):
            if self.feature_kinds[feature] == KIND_CONTINUOUS:
                cuts = self._continuous_cuts(self.X[:, feature], n_bins)
                bin_edges[feature] = cuts.astype(np.float64)
                n_bins_per_feature[feature] = len(cuts) + 1
            else:
                n_bins_per_feature[feature] = int(self.X[:, feature].max()) + 1

        # Get the smallest unsigned int type that can index every bin (max bins - 1)
        bin_dtype = np.min_scalar_type(int(n_bins_per_feature.max()) - 1)
        
        # Create sample-bin lookup table
        bin_idx = np.empty((self.n_samples, self.n_features), dtype=bin_dtype)
        for feature in range(self.n_features):
            if self.feature_kinds[feature] == KIND_CONTINUOUS:
                bin_idx[:, feature] = np.searchsorted(bin_edges[feature], self.X[:, feature])
            else:
                bin_idx[:, feature] = self.X[:, feature].astype(bin_dtype)
        return bin_edges, n_bins_per_feature, bin_idx

    @staticmethod
    def _continuous_cuts(column: ndarray, n_bins: int) -> ndarray:
        """
        Split thresholds for one continuous feature, placed at midpoints between
        observed quantile values.
        When the feature has <= n_bins distinct values, each consecutive pair of
        observed values gets a midpoint cut.

        Args:
            column (ndarray): one continuous feature's values.
            n_bins (int): max bins for the feature.

        Returns:
            ndarray: the sorted float64 cut thresholds (empty for a constant feature).
        """
        # Get unique values
        values = np.unique(column)
        
        # Single-valued features do not get a cut
        if len(values) <= 1:
            return np.empty(0, dtype=np.float64)
        
        # If there are fewer than n_bins unique values, then bin by midpoints between values
        if len(values) <= n_bins + 1:
            return (values[:-1] + values[1:]) / 2.0
        
        # Bin by midpoints between quantiles
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        q = np.quantile(column, quantiles)
        pos = np.clip(np.searchsorted(values, q), 1, len(values) - 1)
        return np.unique((values[pos - 1] + values[pos]) / 2.0)

    # ----- active sample for complexity + rule application -----

    def set_active_sample(self, sub_idx: ndarray | None) -> None:
        """
        Install the sample used for data-dependent complexity and rule application,
        and reset the apply cache.

        Args:
            sub_idx (ndarray | None): row indices into X, or None for the full
                dataset (no copy).
        """
        self._sample_X = self.X if sub_idx is None else self.X[sub_idx]
        self._apply_cache = {}

    def apply_columns(self, rules: list, dtype=np.bool_) -> ndarray:
        """
        Boolean design matrix of the given rules on the active sample.

        Each rule's column is computed once per sample and cached, so repeated
        assemblies (refit, DFO, reoptimization) reuse it instead of re-applying.

        Args:
            rules (list): the Rule objects to build columns for.
            dtype: the output dtype (bool by default, float64 for DFO).

        Returns:
            ndarray: (n_active, len(rules)) design over the active sample.
        """
        sample = self._sample_X if self._sample_X is not None else self.X
        out = np.empty((sample.shape[0], len(rules)), dtype=dtype)
        for col, rule in enumerate(rules):
            column = self._apply_cache.get(rule)
            if column is None:
                column = rule.apply(sample)
                self._apply_cache[rule] = column
            out[:, col] = column
        return out

    def activation(self, rule) -> ndarray:
        """
        Boolean activation column of ``rule`` on the active sample, sharing the
        apply_columns cache (so neither path recomputes the other's column).

        Args:
            rule: the Rule to activate.

        Returns:
            ndarray: (n_active,) bool activation column.
        """
        column = self._apply_cache.get(rule)
        if column is None:
            sample = self._sample_X if self._sample_X is not None else self.X
            column = rule.apply(sample)
            self._apply_cache[rule] = column
        return column

    def rule_signature(self, rule) -> tuple:
        """
        Per-rule deduplication key on the ACTIVE sample. Two rules are considered
        equivalent (requiring deduplication) if they have the same subsample activation,
        feature set, and complexity measures.

        Args:
            rule: the Rule to key.

        Returns:
            tuple: (activation hash,
                    feature-index frozenset,
                    per-objective complexity tuple).
        """
        sample = self._sample_X if self._sample_X is not None else self.X
        activation = self.activation(rule)
        feature_set = (frozenset(int(f) for f in rule.cont_feature_indices)
                       | frozenset(int(f) for f in rule.catg_feature_indices))
        complexity = tuple(float(obj.rule_complexity(rule, sample))
                           for obj in self.complex_objs)
        return (hash(activation.tobytes()), feature_set, complexity)

    # ----- pool mutators -----

    def add_new_rules(self, rules: list) -> None:
        """
        Insert rules not already present. Computing their penalties:
        structural penalties computed immediately; data-dependent penalties computed
        when a sample is installed.

        Args:
            rules (list): candidate Rule objects (duplicates and existing rules are
                skipped).
        """
        # Deduplicate the input and drop rules already in the pool
        novel = [rule for rule in dict.fromkeys(rules) if rule not in self._index]
        if not novel:
            return

        # One penalty row per complexity objective. Compute structural objectives immediately;
        # defer data-dependent objectives to the next subsample.
        penalties = np.zeros((len(self.complex_objs), len(novel)), dtype=np.float64)
        for obj_idx, obj in enumerate(self.complex_objs):
            if self._is_dynamic[obj_idx] and self._sample_X is None:
                continue
            penalties[obj_idx] = [obj.rule_complexity(rule, self._sample_X) for rule in novel]

        # Merge new rules into population
        start = len(self.rules)
        for offset, rule in enumerate(novel):
            self._index[rule] = start + offset
            self.rules.append(rule)
        self.complex_penalties = np.concatenate([self.complex_penalties, penalties], axis=1)

    def refresh_dynamic_penalties(self) -> None:
        """Recompute the data-dependent objective rows for all pool rules against
        the current active sample (a no-op when no objective is data-dependent)."""
        if self._sample_X is None or not self._is_dynamic.any() or not self.rules:
            return
        for obj_idx in np.nonzero(self._is_dynamic)[0]:
            obj = self.complex_objs[obj_idx]
            self.complex_penalties[obj_idx] = [obj.rule_complexity(rule, self._sample_X)
                                               for rule in self.rules]

    def prune_rules(self, rules_to_keep: list) -> None:
        """
        Drop every rule not in rules_to_keep (deduplicated).

        Args:
            rules_to_keep (list): the Rule objects to retain.
        """
        # Deduplicate rules_to_keep, keeping those still in the pool
        keep_idxs = [self._index[rule] for rule in dict.fromkeys(rules_to_keep)
                     if rule in self._index]

        # Prune rules and caches
        self.rules = [self.rules[i] for i in keep_idxs]
        self.complex_penalties = self.complex_penalties[:, keep_idxs]
        self._index = {rule: i for i, rule in enumerate(self.rules)}
        self._apply_cache = {rule: column for rule, column in self._apply_cache.items()
                             if rule in self._index}

    def indices_for(self, rules: list) -> list:
        """
        Pool column indices for an ordered list of rules.

        Args:
            rules (list): the Rule objects to look up (must be in the pool).

        Returns:
            list: the pool column index of each rule, in order.
        """
        return [self._index[rule] for rule in rules]
