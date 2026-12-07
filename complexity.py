"""
Complexity objectives that penalize rules. Two evaluations per objective:
1) rule_complexity: the exact complexity of a formed rule.
2) candidate_complexity: the complexity for every candidate split
   appended to a given base rule at once, returned as a vector over candidate
   split thresholds.
"""

import numpy as np
from numpy import ndarray

from rule import Rule


class Complexity:
    """
    No-op base objective: zero complexity everywhere.

    Subclasses override rule_complexity (the exact complexity of a formed rule) and
    candidate_complexity (complexity for each candidate split appended to a base rule,
    vectorized).

    Attributes:
    is_data_dependent   bool    True if this complexity objective depends on the sample X.
    """

    is_data_dependent = False

    def rule_complexity(self, rule: Rule, X: ndarray | None = None) -> float:
        """
        Exact complexity of a formed rule.

        Args:
            rule (Rule): the rule to score.
            X (ndarray | None): sample matrix; used only by data-dependent
                (coverage) objectives, ignored by structural ones.

        Returns:
            float: the objective's complexity of ``rule``.
        """
        return 0.0

    def candidate_complexity(
        self,
        base_rule:       Rule,
        base_complexity: float,
        feature_idx:     int,
        joint_counts:    ndarray,
        split_counts:    ndarray,
        n_samples:       int,
    ) -> ndarray:
        """
        Complexity for every candidate split appended to a base rule at once
        (vectorized over candidate thresholds).

        Args:
            base_rule (Rule): the rule being extended.
            base_complexity (float): precomputed complexity of the base rule.
            feature_idx (int): the feature the candidate split is on.
            joint_counts (ndarray): per-candidate count of samples satisfying the
                combined base rule + split.
            split_counts (ndarray): per-candidate count satisfying the split alone.
            n_samples (int): number of samples.

        Returns:
            ndarray: complexity of each candidate.
        """
        return np.zeros(len(joint_counts), dtype=np.float64)


class RuleComplexity(Complexity):
    """
    Number of rules: every rule costs 1. Appending a split keeps it one rule, so
    the candidate complexity equals the base complexity.
    """

    def rule_complexity(self, rule: Rule, X: ndarray | None = None) -> float:
        """Every rule costs 1.0."""
        return 1.0

    def candidate_complexity(self, base_rule, base_complexity, feature_idx,
                             joint_counts, split_counts, n_samples) -> ndarray:
        """Appending a split keeps one rule (no change in complexity)."""
        return np.full(len(joint_counts), base_complexity, dtype=np.float64)


class SplitComplexity(Complexity):
    """
    Total number of splits: a rule costs len(rule); appending one split adds 1.
    """

    def rule_complexity(self, rule: Rule, X: ndarray | None = None) -> float:
        """A rule costs its number of splits, len(rule)."""
        return float(len(rule))

    def candidate_complexity(self, base_rule, base_complexity, feature_idx,
                             joint_counts, split_counts, n_samples) -> ndarray:
        """Appending one split adds 1 to the base complexity."""
        return np.full(len(joint_counts), base_complexity + 1.0, dtype=np.float64)


class FeatureComplexity(Complexity):
    """
    Number of distinct features used (optionally per-feature weighted). Appending
    a split costs the feature's weight only if it is new to the rule.

    Attributes:
    feature_weights   ndarray|None   per-feature weight (None -> every feature costs 1)
    """

    def __init__(self, feature_weights: ndarray | None = None):
        """Store per-feature weights (None makes every distinct feature cost 1)."""
        self.feature_weights = feature_weights

    @staticmethod
    def _feature_indices(rule: Rule) -> ndarray:
        """All feature indices among the rule's splits (continuous then categorical)."""
        return np.concatenate([rule.cont_feature_indices, rule.catg_feature_indices])

    def _feature_cost(self, feature_idx: int) -> float:
        """Weight of feature ``feature_idx`` (1.0 when unweighted)."""
        return 1.0 if self.feature_weights is None else float(self.feature_weights[feature_idx])

    def rule_complexity(self, rule: Rule, X: ndarray | None = None) -> float:
        """Total weight of the distinct features the rule uses."""
        unique_features = np.unique(self._feature_indices(rule))
        if self.feature_weights is None:
            return float(unique_features.size)
        return float(self.feature_weights[unique_features].sum())

    def candidate_complexity(self, base_rule, base_complexity, feature_idx,
                             joint_counts, split_counts, n_samples) -> ndarray:
        """Adds the feature's weight only if it is new to the base rule."""
        added = (0.0 if feature_idx in self._feature_indices(base_rule)
                 else self._feature_cost(feature_idx))
        return np.full(len(joint_counts), base_complexity + added, dtype=np.float64)


class RuleActivationComplexity(Complexity):
    """
    Coverage: the fraction of samples satisfying the whole rule. The candidate
    complexity is the extended rule's coverage, computed joint_counts / n.

    Attributes:
    is_data_dependent   bool    True -- coverage depends on the sample X
    """

    is_data_dependent = True

    def rule_complexity(self, rule: Rule, X: ndarray | None = None) -> float:
        """Fraction of samples in X that satisfy the whole rule."""
        return float(rule.apply(X).mean())

    def candidate_complexity(self, base_rule, base_complexity, feature_idx,
                             joint_counts, split_counts, n_samples) -> ndarray:
        """The extended rule's coverage, joint_counts / n_samples."""
        return joint_counts.astype(np.float64) / n_samples


class SplitActivationComplexity(Complexity):
    """
    Expected number of splits a random sample satisfies.
    Appending a split adds that split's own rate, split_counts / n.

    Attributes:
    is_data_dependent   bool    True -- satisfaction rates depend on the sample X
    """

    is_data_dependent = True

    def rule_complexity(self, rule: Rule, X: ndarray | None = None) -> float:
        """Sum over splits of each split's satisfaction rate on X (0.0 if empty)."""
        if len(rule) == 0:
            return 0.0
        return float(rule.apply_splits(X).mean(axis=0).sum())

    def candidate_complexity(self, base_rule, base_complexity, feature_idx,
                             joint_counts, split_counts, n_samples) -> ndarray:
        """Adds the candidate split's own satisfaction rate, split_counts / n_samples."""
        return base_complexity + split_counts.astype(np.float64) / n_samples
