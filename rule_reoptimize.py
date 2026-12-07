"""
Local-search rule reoptimization with histogram-based split search.

Reoptimizes one active rule (rule_old) of a model around the model's current
prediction theta. The per-sample statistics h_i = l_i''(theta_i) and
w_i = h_i v_i - l_i'(theta_i), with v_i = b + beta_old rule_old(x_i), are computed
once and held fixed, so every _best_split call scores its candidate as a
replacement of rule_old under the same quadratic approximation. A candidate rule
(rule_new) scores its quadratic-model value V_new plus its weighted complexity
penalty (the objective weights dotted with the rule's per-objective complexities):

    Z = V_new + complexity(rule_new),
    V_new = -(H W_new - H_new W)^2 / (2 n H (H_new (H - H_new) + 2 n H alpha)),

where H = sum h_i, W = sum w_i, and H_new, W_new are the same sums of h_i, w_i but
restricted to samples satisfying rule_new.

Each split of rule_old is re-searched in turn (coordinate descent). The split
currently in the slot (the incumbent) is scored exactly as a candidate alongside
dropping the slot and the histogram sweep, and is kept on ties.

After building rule_new, it replaces rule_old in the active support iff
V_new + complexity(rule_new) < 0, else rule_old is dropped without replacement.
As a safety net, rule_old is kept unchanged (and counted) if Z(rule_new) ever
exceeds Z(rule_old).
"""

import numpy as np
from numpy import ndarray
from numpy.random import Generator

from loss_functions import Loss
from rule import Rule, KIND_CONTINUOUS, KIND_CATEGORICAL
from sor import SumOfRules
from rule_population import RulePopulation

# A slot trigger needs the incumbent to beat the alternative's exact score by more than
# max(TRIGGER_ATOL, TRIGGER_RTOL * max(|scores|)); smaller margins are float noise.
TRIGGER_RTOL = 1e-9
TRIGGER_ATOL = 1e-12

# Counter names reported (and reset) by pop_stats().
STAT_NAMES = ("n_calls", "n_slots", "n_slots_catg", "n_slot_triggers",
              "n_slot_triggers_catg", "n_rule_triggers", "n_guard")


class RuleReoptimize:
    """
    Reoptimizes one rule of a model.
    Call set_active(sub_idx, y) once per generation before reoptimize() to install the subsample.

    Attributes:
    loss                 Loss             loss supplying the quadratic-model derivatives
    rule_pop             RulePopulation   rule pool (bins, feature kinds, complexity)
    max_splits_per_rule  int              cap on splits in a reoptimized rule
    max_catg_per_split   int              cap on categories per categorical split
    alpha                float            ridge coefficient on the rule coefficients
    rng                  Generator        random source for slot order and tie-breaks
    n_features           int              number of features
    n_calls              int              reoptimize() calls since the last pop_stats()
    n_slots              int              slot searches with an incumbent split
    n_slots_catg         int              ... whose incumbent is a categorical split
    n_slot_triggers      int              slot searches where the incumbent split genuinely
                                          beat (beyond float noise) a different alternative:
                                          dropping the slot or the best sweep candidate
    n_slot_triggers_catg int              ... whose incumbent is a categorical split
    n_rule_triggers      int              calls with at least one slot trigger
    n_guard              int              calls where the safety net kept rule_old
                                          (Z(rule_new) > Z(rule_old); expected 0)
    trigger_log          list | None      if a list, one dict per slot trigger is appended
                                          (instrumentation; None by default)
    """

    def __init__(
        self,
        loss:                Loss,
        rule_pop:            RulePopulation,
        max_splits_per_rule: int,
        max_catg_per_split:  int = 32,
        alpha:               float = 0.0,
        rng:                 Generator | None = None,
    ):
        """
        Args:
            loss (Loss): loss supplying per-sample derivatives for the quadratic model.
            rule_pop (RulePopulation): rule pool (bins, feature kinds, complexity objectives).
            max_splits_per_rule (int): cap on the number of splits in a reoptimized rule.
            max_catg_per_split (int): cap on categories per categorical split.
            alpha (float): ridge coefficient on the rule coefficients.
            rng (Generator | None): random source (defaults to a fresh default_rng).
        """
        self.loss = loss
        self.rule_pop = rule_pop
        self.max_splits_per_rule = int(max_splits_per_rule)
        self.max_catg_per_split = int(max_catg_per_split)
        self.alpha = float(alpha)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n_features = rule_pop.n_features
        self.trigger_log = None
        for name in STAT_NAMES:
            setattr(self, name, 0)

    def pop_stats(self) -> dict:
        """
        Return the trigger counters accumulated since the last call, then reset them.

        Returns:
            dict: STAT_NAMES -> int.
        """
        stats = {name: int(getattr(self, name)) for name in STAT_NAMES}
        for name in STAT_NAMES:
            setattr(self, name, 0)
        return stats

    def set_active(self, sub_idx: ndarray, y: ndarray) -> None:
        """
        Install the active subsample: cache its bin table, targets, and the
        per-feature bin counts of the whole subsample.

        Args:
            sub_idx (ndarray): row indices into rule_pop.X selecting the subsample.
            y (ndarray): the full-data targets (indexed by sub_idx internally).
        """
        self._X_active = self.rule_pop.X[sub_idx]
        self._bin_idx_active = self.rule_pop.bin_idx[sub_idx]
        self._y_active = y[sub_idx]
        self.n_active = int(sub_idx.size)
        self._sample_bin_count = [
            np.bincount(self._bin_idx_active[:, feature].astype(np.int64),
                        minlength=int(self.rule_pop.n_bins_per_feature[feature]))
            for feature in range(self.n_features)
        ]

    # ----- public API -----

    def reoptimize(
        self,
        rule_idx:          int,
        model:             SumOfRules,
        rule_apply_active: ndarray,
        objective_weights: ndarray,
    ) -> SumOfRules:
        """
        Reoptimize model.rules[rule_idx] and return the updated model.

        Args:
            rule_idx (int): index of the model rule (rule_old) to reoptimize.
            model (SumOfRules): the model whose rule is reoptimized.
            rule_apply_active (ndarray): (n_active, n_rules) precomputed apply matrix
                of the model on the active subsample.
            objective_weights (ndarray): (n_objectives,) complexity weights lambda.

        Returns:
            SumOfRules: the model with the given replaced or dropped;
                if replaced, a warm-start coefficient for the replacement is set.
        """
        self._lambda = np.asarray(objective_weights, dtype=np.float64)
        self.n_calls += 1

        # Statistics around the current prediction theta
        apply_matrix = rule_apply_active.astype(np.float64)
        theta = apply_matrix @ model.coef + model.intercept
        grad = self.loss.per_sample_first_derivative(self._y_active, theta)
        h = self.loss.per_sample_second_derivative(self._y_active, theta)
        v = model.intercept + model.coef[rule_idx] * apply_matrix[:, rule_idx]
        w = h * v - grad
        self._h, self._w = h, w
        self._H, self._W = float(h.sum()), float(w.sum())
        if not np.isfinite(self._H) or self._H <= 0.0:
            return model

        # Slots aligned to rule_old's splits: an entry becomes None (split dropped)
        # or a new split tuple (split replaced).
        rule_old = model.rules[rule_idx]
        slots = rule_old.get_splits()

        # Phase 1: replace (or drop) each original split. Each slot is visited once, so
        # the split still in it is the original, passed as the incumbent candidate.
        slot_triggers_before = self.n_slot_triggers
        for slot_idx in self.rng.permutation(len(rule_old)):
            base_splits = [s for i, s in enumerate(slots) if i != slot_idx and s is not None]
            slots[slot_idx], _ = self._best_split(base_splits, incumbent=slots[slot_idx])
        if self.n_slot_triggers > slot_triggers_before:
            self.n_rule_triggers += 1

        current_splits = [s for s in slots if s is not None]

        # Phase 2: optionally grow the rule by one split.
        if len(current_splits) < self.max_splits_per_rule:
            grown, _ = self._best_split(current_splits)
            if grown is not None:
                current_splits.append(grown)

        # Drop splits that are vacuous/redundant on the active subsample (random
        # scan order so mutually-redundant splits are dropped without index bias)
        current_splits = Rule.drop_vacuous_splits(current_splits, self._X_active, self.rng)

        # Phase 3: admit rule_new if it beats dropping the rule; else drop rule_old.
        rule_new = Rule.from_splits(current_splits)
        score_new, H_new, W_new = self._rule_score(rule_new)
        admit = score_new < 0.0

        # Safety net (expected never to fire): if rule_new scores worse than rule_old,
        # fall back to the better of keeping rule_old and dropping it.
        score_old, _, _ = self._rule_score(rule_old)
        if score_new > score_old + 1e-12 * max(1.0, abs(score_old)):
            self.n_guard += 1
            if score_old < 0.0:
                return model
            admit = False

        # Phase 4: edit the rule list and set the new coefficient for the added rule, if applicable
        rules = list(model.rules)
        coef = model.coef.copy()
        if admit:
            rules[rule_idx] = rule_new
            coef[rule_idx] = self._candidate_coef(H_new, W_new)
        else:
            del rules[rule_idx]
            coef = np.delete(coef, rule_idx)
        return SumOfRules(rules, coef, model.intercept, loss=self.loss)

    # ----- BestSplit -----

    def _best_split(self, base_splits: list, incumbent: tuple | None = None) -> tuple:
        """
        Best single split to append to the base rule, or None if no split beats the
        score of the base rule alone (dropping the slot).

        When given, the incumbent split (the one currently in the slot) is scored
        exactly and is also a candidate; it wins ties, so the result never scores
        worse than base + incumbent.

        Args:
            base_splits (list): the base rule's splits in Rule.get_splits form.
            incumbent (tuple | None): the split currently in the slot, or None.

        Returns:
            tuple: (split (kind, feature, valid_set) or None, its score Z). For a sweep
                winner the score is the sweep's, which never underestimates the exact
                score of the built rule.
        """
        # Collect stats for the base rule
        base_rule = Rule.from_splits(base_splits)
        active = base_rule.apply(self._X_active)               # samples satisfying the base rule
        H_R = float(self._h[active].sum())
        W_R = float(self._w[active].sum())
        
        # Compute base rule score (the score of dropping the slot)
        base_complexity_per_obj = [obj.rule_complexity(base_rule, self._X_active)
                                   for obj in self.rule_pop.complex_objs]
        best_score = self._candidate_value(H_R, W_R) + self._lambda @ base_complexity_per_obj
        best_split = None

        # Collect stats and bins for the active subsample
        h_active = self._h[active]
        w_active = self._w[active]
        bins_active = self._bin_idx_active[active]

        for feature in range(self.n_features):
            n_bins = int(self.rule_pop.n_bins_per_feature[feature])
            if n_bins <= 1:
                continue
            feature_bins = bins_active[:, feature].astype(np.int64)
            
            # Compute per-bin statistics
            H_hist = np.bincount(feature_bins, weights=h_active, minlength=n_bins)
            W_hist = np.bincount(feature_bins, weights=w_active, minlength=n_bins)
            joint_hist = np.bincount(feature_bins, minlength=n_bins).astype(np.float64)

            is_continuous = self.rule_pop.feature_kinds[feature] == KIND_CONTINUOUS
            
            # Continuous: bins are already threshold-ordered; every cut is a candidate.
            # Categorical: order by W/H; drop empty categories
            if is_continuous:
                order = np.arange(n_bins)
                max_catg = None
            else:
                order = self._fisher_order(W_hist, H_hist)
                n_used = int((H_hist > 0).sum())     # non-empty categories (sorted first, will be removed by order)
                order = order[:n_used]
                if order.size < 2:                   # <2 usable categories -> no split
                    continue
                max_catg = self.max_catg_per_split
            split_hist = self._sample_bin_count[feature].astype(np.float64)[order]

            # Get best split by sweeping across the cuts
            score, candidate = self._sweep_cuts(
                feature, is_continuous, order, base_rule, base_complexity_per_obj,
                H_hist[order], W_hist[order], joint_hist[order], split_hist, max_catg)
            if candidate is not None and score < best_score:
                best_score = score
                best_split = candidate

        # Incumbent split: score base + incumbent exactly; keep it on ties
        if incumbent is not None:
            is_catg = incumbent[0] == KIND_CATEGORICAL
            self.n_slots += 1
            self.n_slots_catg += int(is_catg)
            incumbent_rule = Rule.from_splits(base_splits + [incumbent])
            incumbent_score, _, _ = self._rule_score(incumbent_rule)
            if incumbent_score <= best_score:
                self._count_trigger(incumbent, incumbent_rule, incumbent_score,
                                    base_splits, best_split, best_score)
                best_score = incumbent_score
                best_split = incumbent
        return best_split, best_score

    def _count_trigger(
        self,
        incumbent:       tuple,
        incumbent_rule:  Rule,
        incumbent_score: float,
        base_splits:     list,
        best_split:      tuple | None,
        best_score:      float,
    ) -> None:
        """
        Count a slot trigger if the kept incumbent genuinely beats the best alternative.
        Ties are not triggers: the alternative builds the same rule, or the incumbent's
        margin over the alternative's exact score is within float noise.

        Args:
            incumbent (tuple): the incumbent split.
            incumbent_rule (Rule): base + incumbent.
            incumbent_score (float): its exact score.
            base_splits (list): the base rule's splits.
            best_split (tuple | None): the best sweep candidate, or None (drop the slot).
            best_score (float): its score (exact for dropping; the sweep's otherwise).
        """
        # The alternative's exact score (dropping the slot is already exact)
        if best_split is None:
            alternative_score = best_score
        else:
            alternative_rule = Rule.from_splits(base_splits + [best_split])
            if alternative_rule == incumbent_rule:
                return
            alternative_score, _, _ = self._rule_score(alternative_rule)

        margin = alternative_score - incumbent_score
        tol = max(TRIGGER_ATOL, TRIGGER_RTOL * max(abs(alternative_score), abs(incumbent_score)))
        if margin <= tol:
            return
        is_catg = incumbent[0] == KIND_CATEGORICAL
        self.n_slot_triggers += 1
        self.n_slot_triggers_catg += int(is_catg)
        if self.trigger_log is not None:
            self.trigger_log.append({
                "kind":                "categorical" if is_catg else "continuous",
                "feature":             int(incumbent[1]),
                "n_categories":        len(incumbent[2]) if is_catg else 0,
                "n_levels":            (int(self.rule_pop.n_bins_per_feature[incumbent[1]])
                                        if is_catg else 0),
                "n_base_splits":       len(base_splits),
                "alternative":         "drop" if best_split is None else "sweep",
                "alternative_feature": -1 if best_split is None else int(best_split[1]),
                "incumbent_score":     float(incumbent_score),
                "alternative_score":   float(alternative_score),
                "margin":              float(margin),
            })

    def _sweep_cuts(
        self,
        feature:                 int,
        is_continuous:           bool,
        order:                   ndarray,
        base_rule:               Rule,
        base_complexity_per_obj: list,
        H_hist:                  ndarray,
        W_hist:                  ndarray,
        joint_hist:              ndarray,
        split_hist:              ndarray,
        max_catg:                int | None = None,
    ) -> tuple:
        """
        Vectorized scoring of every cut (both directions) on one feature.

        The "forward" side of cut k keeps the bins after the cut (the suffix); the
        "backward" side keeps the bins up to the cut (the prefix). Cumulative sums
        give each side's H_new, W_new, activation count, and split-alone count.

        When max_catg is given (categorical features) the selected side is restricted
        to at most max_catg bins from the left/right ends of the sorted bins.

        Args:
            feature (int): the feature index being swept.
            is_continuous (bool): whether feature is continuous (else categorical).
            order (ndarray): bin indices in cut order (identity continuous, W/H
                categorical).
            base_rule (Rule): the rule the candidate split is appended to.
            base_complexity_per_obj (list): per-objective complexity of the base rule.
            H_hist (ndarray): per-bin h-weighted sums, ordered by order.
            W_hist (ndarray): per-bin w-weighted sums, ordered by order.
            joint_hist (ndarray): per-bin base-rule-satisfying counts, ordered by order.
            split_hist (ndarray): per-bin whole-subsample counts, ordered by order.
            max_catg (int | None): cap on categories on the selected side, or None.

        Returns:
            tuple: (best_score float, split (kind, feature, valid_set) or None).
        """
        # Prefix cumulative sums over cuts (cut k partitions the bins into the prefix
        # [0..k] and the suffix (k..]).
        H_prefix = np.cumsum(H_hist)[:-1]
        W_prefix = np.cumsum(W_hist)[:-1]
        joint_prefix = np.cumsum(joint_hist)[:-1]
        split_prefix = np.cumsum(split_hist)[:-1]
        H_R, W_R = H_hist.sum(), W_hist.sum()
        joint_total, split_total = joint_hist.sum(), split_hist.sum()

        # "forward" keeps the bins after cut k (the suffix, n_cuts - k bins);
        # "backward" keeps the bins up to cut k (the prefix, k + 1 bins).
        n_cuts = H_prefix.size
        forward = (H_R - H_prefix, W_R - W_prefix,
                   joint_total - joint_prefix, split_total - split_prefix)
        backward = (H_prefix, W_prefix, joint_prefix, split_prefix)

        # Score each direction. Under a max_catg cap the valid cuts form a contiguous run
        # (a suffix of cuts forward, a prefix of cuts backward), so the stats are
        # sliced to that run before scoring using lo/hi slices.
        best_score, best_split = np.inf, None
        for is_forward, (H_new, W_new, joint, split) in ((True, forward), (False, backward)):
            if max_catg is None:
                lo, hi = 0, n_cuts
            elif is_forward:
                lo, hi = max(0, n_cuts - max_catg), n_cuts    # forward keeps n_cuts-k bins
            else:
                lo, hi = 0, min(max_catg, n_cuts)             # backward keeps k+1 bins
            score = (self._candidate_value_vec(H_new[lo:hi], W_new[lo:hi])
                     + self._candidate_complexity(base_rule, base_complexity_per_obj,
                                                   feature, joint[lo:hi], split[lo:hi]))
            local = int(np.argmin(score))
            if score[local] < best_score:
                best_score = float(score[local])
                best_split = self._build_split(feature, is_continuous, order, lo + local, is_forward)
        return best_score, best_split

    # ----- value V_new and optimal coefficient -----

    def _gain_and_denominator(self, H_new, W_new) -> tuple:
        """
        The V_new / coefficient terms shared by the scalar and vectorized paths:
            gain (H W_new - H_new W)
            denominator H_new (H - H_new) + 2 n H alpha.
        Both expressions are element-wise, so scalar and array callers reuse them.

        Args:
            H_new (float | ndarray): h-weighted sum over rule_new-satisfying samples.
            W_new (float | ndarray): w-weighted sum over rule_new-satisfying samples.

        Returns:
            tuple: (gain, denom), each matching the shape of H_new / W_new.
        """
        gain = self._H * W_new - H_new * self._W
        denom = H_new * (self._H - H_new) + 2.0 * self.n_active * self._H * self.alpha
        return gain, denom

    def _candidate_value(self, H_new: float, W_new: float) -> float:
        """
        Scalar V_new; 0 for a degenerate denominator (rule contributes nothing).

        Args:
            H_new (float): h-weighted sum over rule_new-satisfying samples.
            W_new (float): w-weighted sum over rule_new-satisfying samples.

        Returns:
            float: the candidate value V_new.
        """
        gain, denom = self._gain_and_denominator(H_new, W_new)
        if denom <= 0.0:
            return 0.0
        return -(gain ** 2) / (2.0 * self.n_active * self._H * denom)

    def _candidate_value_vec(self, H_new: ndarray, W_new: ndarray) -> ndarray:
        """
        Vectorized V_new; +inf where the denominator is non-positive so those
        candidates are never selected.

        Args:
            H_new (ndarray): per-cut h-weighted sums over rule_new-satisfying samples.
            W_new (ndarray): per-cut w-weighted sums over rule_new-satisfying samples.

        Returns:
            ndarray: per-cut value V_new (+inf at non-positive denominators).
        """
        gain, denom = self._gain_and_denominator(H_new, W_new)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = -(gain ** 2) / (2.0 * self.n_active * self._H * denom)
        return np.where(denom > 0.0, value, np.inf)

    def _candidate_coef(self, H_new: float, W_new: float) -> float:
        """
        The optimal replacement coefficient (0 at a degenerate denominator).

        Args:
            H_new (float): h-weighted sum over rule_new-satisfying samples.
            W_new (float): w-weighted sum over rule_new-satisfying samples.

        Returns:
            float: the warm-start coefficient for rule_new.
        """
        gain, denom = self._gain_and_denominator(H_new, W_new)
        return 0.0 if denom <= 0.0 else gain / denom

    def _rule_score(self, rule: Rule) -> tuple:
        """
        Exact score Z = V + weighted complexity of a formed rule, as a replacement
        of rule_old.

        Args:
            rule (Rule): the rule to score.

        Returns:
            tuple: (Z float, H_R float, W_R float), where H_R, W_R are the h, w sums
                over the samples satisfying the rule.
        """
        mask = rule.apply(self._X_active)
        H_R = float(self._h[mask].sum())
        W_R = float(self._w[mask].sum())
        return self._candidate_value(H_R, W_R) + self._rule_complexity(rule), H_R, W_R

    # ----- complexity -----

    def _rule_complexity(self, rule: Rule) -> float:
        """
        Total weighted complexity of a rule: the objective weights dotted with the
        rule's per-objective complexities, each complexity objective evaluated on
        the active sample.

        Args:
            rule (Rule): the rule to score.

        Returns:
            float: the weighted complexity of the rule.
        """
        per_obj = [obj.rule_complexity(rule, self._X_active)
                   for obj in self.rule_pop.complex_objs]
        return float(self._lambda @ per_obj)

    def _candidate_complexity(
        self,
        base_rule:               Rule,
        base_complexity_per_obj: list,
        feature:                 int,
        joint_counts:            ndarray,
        split_counts:            ndarray,
    ) -> ndarray:
        """
        Weighted complexity of the candidate rule, evaluated for every candidate cut
        at once (vectorized): the objective weights dotted with the candidate's
        per-objective complexities.

        Args:
            base_rule (Rule): the rule the candidate split is appended to.
            base_complexity_per_obj (list): per-objective complexity of the base rule.
            feature (int): the feature index of the candidate split.
            joint_counts (ndarray): per-cut rule_new activation counts.
            split_counts (ndarray): per-cut whole-subsample counts of the split alone.

        Returns:
            ndarray: per-cut weighted complexity of rule_new.
        """
        total = np.zeros(len(joint_counts), dtype=np.float64)
        for obj_idx, obj in enumerate(self.rule_pop.complex_objs):
            weight = self._lambda[obj_idx]
            if weight != 0.0:
                total += weight * obj.candidate_complexity(
                    base_rule, base_complexity_per_obj[obj_idx], feature,
                    joint_counts, split_counts, self.n_active)
        return total

    # ----- split construction -----

    @staticmethod
    def _fisher_order(W_hist: ndarray, H_hist: ndarray) -> ndarray:
        """
        Categories sorted ascending by W/H.
        Empty categories (H == 0) get +inf and sort last.

        Args:
            W_hist (ndarray): per-category w-weighted sums.
            H_hist (ndarray): per-category h-weighted sums.

        Returns:
            ndarray: category indices in ascending W/H order (empties last).
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(H_hist > 0, W_hist / H_hist, np.inf)
        return np.argsort(ratio, kind="stable")

    def _build_split(
        self,
        feature:       int,
        is_continuous: bool,
        order:         ndarray,
        cut:           int,
        forward:       bool,
    ) -> tuple:
        """
        Split in Rule.get_splits form (kind, feature, valid_set) for the chosen cut/direction.
        "forward" keeps the bins after the cut:
            continuous (tau, inf) (direction False),
            categorical the suffix category set.
        "backward" keeps the bins up to the cut:
            continuous (-inf, tau] (direction True),
            categorical the prefix category set.

        Args:
            feature (int): the feature index.
            is_continuous (bool): whether feature is continuous (else categorical).
            order (ndarray): bin indices in cut order.
            cut (int): the chosen cut index into order.
            forward (bool): keep the bins after the cut (True) or up to it (False).

        Returns:
            tuple: the split (kind, feature, valid_set).
        """
        if is_continuous:
            threshold = float(self.rule_pop.bin_edges[feature][cut])
            # forward -> (tau, inf) -> direction False; backward -> (-inf, tau] -> direction True
            return (KIND_CONTINUOUS, int(feature), (threshold, not forward))
        members = order[cut + 1:] if forward else order[: cut + 1]
        return (KIND_CATEGORICAL, int(feature), frozenset(int(c) for c in members))
