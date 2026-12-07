"""
Seeds the GA's initial sum-of-rules population.

A PopulationInitializer turns the driver's data and configuration into the
initial list of SumOfRules models. It defines only the rule structure of
each model; coefficients are left at zero for the driver to fit when it scores
the population.
"""

import numpy as np

from rule import Rule, KIND_CONTINUOUS
from sor import SumOfRules


class PopulationInitializer:
    """
    Base strategy for building the initial list of SumOfRules.

    Subclasses implement build(surpass_driver) and return a list of initialized
    SumOfRules models (with zero coefficients).
    """

    def build(self, surpass_driver) -> list:
        """
        Return the initial seed models (list[SumOfRules], coefficients zero).

        Args:
            surpass_driver (Surpass): the Surpass instance, read for its data and
                configuration.

        Returns:
            list: SumOfRules whose rule lists are the seed supports.
        """
        raise NotImplementedError


class RandomInitializer(PopulationInitializer):
    """
    Random seed: each of the population_size models gets 1..max_rules_per_model
    random rules, and each rule is a conjunction of 1..max_splits_per_rule splits
    on random features.
    A continuous split draws its threshold from the feature's bin edges (or the
    feature's raw values when it has no interior cut) and a random direction.
    A categorical split draws a random non-empty subset of the feature's
    category codes (at most max_catg_per_split of them).
    Each rule is then reduced by dropping vacuous splits against the full data,
    and duplicate rules within a model are collapsed.
    """

    def build(self, surpass_driver) -> list:
        """
        Build the random seed population.

        Args:
            surpass_driver (Surpass): the Surpass instance (read for size bounds,
                rng, loss, rule_pop).

        Returns:
            list: population_size SumOfRules with zero coefficients.
        """
        models = []
        for _ in range(surpass_driver.population_size):
            n_rules = int(surpass_driver.rng.integers(1, surpass_driver.max_rules_per_model + 1))
            rules = list(dict.fromkeys(self._random_rule(surpass_driver) for _ in range(n_rules)))
            models.append(SumOfRules(rules, np.zeros(len(rules)), 0.0, loss=surpass_driver.loss))
        return models

    @staticmethod
    def _random_rule(surpass_driver) -> Rule:
        """
        One random rule of 1..max_splits_per_rule splits, each on a random feature.
        Vacuous splits are removed.

        Args:
            surpass_driver (Surpass): the Surpass instance (read for rng, p,
                rule_pop, X).

        Returns:
            Rule: the random rule.
        """
        rule_pop, rng = surpass_driver.rule_pop, surpass_driver.rng

        # Randomize the number of splits in this rule
        n_splits = int(rng.integers(1, surpass_driver.max_splits_per_rule + 1))

        # Fill in each split
        cont_features, cont_thresholds, cont_directions = [], [], []
        catg_features, catg_sets = [], []
        for feature in rng.integers(0, surpass_driver.p, size=n_splits):
            feature = int(feature)
            if rule_pop.feature_kinds[feature] == KIND_CONTINUOUS:
                # Continuous split: threshold from the bin edges (raw values if no cut)
                edges = rule_pop.bin_edges[feature]
                source = edges if len(edges) else surpass_driver.X[:, feature]
                cont_features.append(feature)
                cont_thresholds.append(float(rng.choice(source)))
                cont_directions.append(rng.random() < 0.5)
            else:
                # Categorical split: a random non-empty subset of the category codes,
                # capped at max_catg_per_split (None / inf means no cap)
                n_cats = int(rule_pop.n_bins_per_feature[feature])
                cap = getattr(surpass_driver, "max_catg_per_split", 32)
                if cap is None or cap == float("inf"):
                    size_upper = n_cats
                else:
                    size_upper = min(n_cats, int(cap) + 1)
                size = int(rng.integers(1, max(2, size_upper)))
                catg_features.append(feature)
                catg_sets.append(frozenset(int(c) for c in
                                           rng.choice(n_cats, size=size, replace=False)))

        # Build the rule and drop vacuous splits against the full data
        rule = Rule(np.array(cont_features, np.int32), np.array(cont_thresholds, np.float64),
                    np.array(cont_directions, bool), np.array(catg_features, np.int32),
                    tuple(catg_sets))
        return Rule.from_splits(Rule.drop_vacuous_splits(rule.get_splits(), surpass_driver.X))
