"""
SumOfRules (SoR): a linear predictor over a list of Rules.

A SoR predicts intercept + sum_j coef_j R_j(x), where each R_j is a Rule (see
rule.py) and R_j(x) = 1 if the sample satisfies rule j, else 0. The rule list is
the model's active support; an output link (loss) maps the linear predictor to
the output space (identity for regression, sigmoid for logistic).
"""

import numpy as np
from numpy import ndarray

from rule import Rule


class SumOfRules:
    """
    Makes predictions ``intercept + sum_j coef_j R_j(x)`` over a rule list.

    The rule list is the active support: every listed rule is active. Duplicate
    rules are merged (coefficients summed) to keep set semantics; zero or
    near-zero coefficients are not pruned here.

    Attributes:
    rules       list[Rule]  the model's rules (the active support)
    coef        float64     one coefficient per rule (aligned to rules)
    intercept   float       additive intercept
    loss        Loss|None   output link for predict (None -> raw linear predictor)
    """

    def __init__(
        self,
        rules:     list,
        coef:      ndarray,
        intercept: float,
        loss=None,
    ):
        """
        Build the model, merging duplicate rules (summing their coefficients).

        Args:
            rules (list): the Rule objects forming the active support.
            coef (ndarray): one coefficient per rule (aligned to ``rules``).
            intercept (float): the additive intercept.
            loss: optional Loss object controlling predict's output link (None
                leaves predict as the raw linear predictor).
        """
        # Merge duplicate rules, summing the coefficients of each first occurrence
        rules = list(rules)
        coef = np.asarray(coef, dtype=np.float64).copy()
        first_occurrence: dict = {}
        for idx, rule in enumerate(rules):
            if rule in first_occurrence:
                coef[first_occurrence[rule]] += coef[idx]
            else:
                first_occurrence[rule] = idx
        keep = list(first_occurrence.values())
        self.rules = [rules[i] for i in keep]
        self.coef = coef[keep]

        # Store the intercept and output link
        self.intercept = float(intercept)
        self.loss = loss

    def __len__(self) -> int:
        """Return the number of rules in the model."""
        return len(self.rules)

    def drop_zero_coefficient_rules(self):
        """
        Return an equivalent model with all zero-coefficient rules removed.

        A zeroed rule leaves the prediction unchanged but still counts toward the
        model's RuleComplexity and enlarges its support set, so it must be dropped
        before the model is scored, deduplicated, selected, or refit.

        Returns:
            SumOfRules: the pruned model (self if every coefficient is nonzero).
        """
        keep = np.nonzero(self.coef)[0]
        if len(keep) == len(self.rules):
            return self
        return SumOfRules([self.rules[i] for i in keep], self.coef[keep],
                          self.intercept, loss=self.loss)

    def apply_rules(self, X: ndarray) -> ndarray:
        """
        Per-rule activation of the model on each sample.

        Args:
            X (ndarray): (n_samples, n_features) feature matrix.

        Returns:
            ndarray: (n_samples, n_rules) bool; column j is rule j's activation.
        """
        out = np.empty((X.shape[0], len(self.rules)), dtype=bool)
        for rule_idx, rule in enumerate(self.rules):
            out[:, rule_idx] = rule.apply(X)
        return out

    def linear_predict(self, X: ndarray) -> ndarray:
        """
        Pre-link linear predictor phi = apply_rules(X) @ coef + intercept.

        Args:
            X (ndarray): (n_samples, n_features) feature matrix.

        Returns:
            ndarray: (n_samples,) float pre-link predictor phi.
        """
        return self.apply_rules(X).astype(np.float64) @ self.coef + self.intercept

    def predict(self, X: ndarray) -> ndarray:
        """
        Output-space prediction (identity for regression, sigmoid for logistic).
        Relabeled models expect X in the original feature values.

        Args:
            X (ndarray): (n_samples, n_features) feature matrix.

        Returns:
            ndarray: (n_samples,) predictions in output space (the raw linear
                predictor when no loss is attached).
        """
        phi = self.linear_predict(X)
        return phi if self.loss is None else self.loss.transform(phi)

    # ----- JSON (dict) representation -----

    def to_dict(self) -> dict:
        """
        JSON-serializable dict: the intercept and one entry per rule pairing its
        coefficient with the rule's to_dict(). The inverse is from_dict.

        Returns:
            dict: {"intercept": float, "rules": [{"coefficient", "rule"}, ...]}.
        """
        return {
            "intercept": float(self.intercept),
            "rules": [
                {"coefficient": float(self.coef[i]), "rule": self.rules[i].to_dict()}
                for i in range(len(self.rules))
            ],
        }

    @classmethod
    def from_dict(cls, data: dict, loss=None):
        """
        Reconstruct a SumOfRules from a to_dict() mapping.

        Args:
            data (dict): a to_dict() mapping (intercept + per-rule
                coefficient/rule).
            loss: the Loss object to attach (controls the output link in predict).

        Returns:
            SumOfRules: the reconstructed model.
        """
        entries = data["rules"]
        rules = [Rule.from_dict(entry["rule"]) for entry in entries]
        coef = np.array([entry["coefficient"] for entry in entries], dtype=np.float64)
        return cls(rules, coef, float(data["intercept"]), loss=loss)

    def scorecard(
        self,
        feature_names=None,
        category_labels=None,
        baseline_label: str = "Intercept / baseline",
        coef_decimals: int = 4,
        arrow: str = "->",
        threshold_format: str = "{:g}",
    ) -> str:
        """
        Aligned additive scorecard: a baseline (intercept) line followed by one
        line per rule, each pairing the rule's to_string with its coefficient.
        Coefficients are signed and right-aligned into a column, e.g.

            Intercept / baseline      ->   +1.2500
            [age <= 2]                ->   -0.7300
            [score > 3] & [color in {red}] ->  +0.4100

        Args:
            feature_names: passed to Rule.to_string for real column names.
            category_labels: passed to Rule.to_string to render category codes as
                their source labels (e.g. a dataset's category_maps).
            baseline_label (str): label for the intercept line.
            coef_decimals (int): fixed-point precision of the coefficient column.
            arrow (str): separator drawn between each label and its coefficient.
            threshold_format (str): str.format template for continuous thresholds.

        Returns:
            str: a multi-line string (no trailing newline).
        """
        # One (label, coefficient) entry per line: the baseline, then each rule
        entries = [(baseline_label, float(self.intercept))]
        for rule, coef in zip(self.rules, self.coef):
            entries.append((rule.to_string(feature_names, category_labels,
                                           threshold_format), float(coef)))

        # Render signed coefficients right-aligned into a fixed-width column
        coef_strings = [f"{coef:+.{coef_decimals}f}" for _label, coef in entries]
        label_width = max(len(label) for label, _coef in entries)
        coef_width = max(len(text) for text in coef_strings)
        return "\n".join(
            f"{label:<{label_width}}  {arrow}  {coef_str:>{coef_width}}"
            for (label, _coef), coef_str in zip(entries, coef_strings))
