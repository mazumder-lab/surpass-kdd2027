"""
Encapsulates Rules: canonical conjunctions of binary splits.

A split is a binary condition applied to a given sample. A split consists
of a feature and a valid set; a sample satisfies the split if its feature value
is in the valid set. A continuous split has valid set of either
(-inf, threshold] or (threshold, +inf), or equivalently, a "x <= threshold"
test or a "x > threshold" test.

A rule is an unordered set of splits. A sample satisfies a rule if and only if
it satisfies all the splits in the rule. Rules are canonicalized at construction
so that redundant splits are removed, keeping only the tightest valid sets.
We say R_j(x) = 1 if satisfied, else 0.
"""

import numpy as np
from numpy import ndarray


KIND_CONTINUOUS = 0
KIND_CATEGORICAL = 1


class Rule:
    """
    Unordered collection of binary splits in canonical, deduplicated form.

    Attributes:
    cont_feature_indices    int32       indices of features in continuous splits
    cont_thresholds         float64     threshold values in continuous splits
    cont_directions         bool        <= (True) or > (False) direction in continuous splits
    catg_feature_indices    int32       indices of features in categorical splits
    catg_sets               tuple[frozenset]    tuple of frozensets of the categorical valid sets
    """

    def __init__(
        self,
        cont_feature_indices:   ndarray,
        cont_thresholds:        ndarray,
        cont_directions:        ndarray,
        catg_feature_indices:   ndarray,
        catg_sets:              tuple,
    ):
        """
        Initialize this rule, canonicalizing the splits.

        Args:
            cont_feature_indices (ndarray): indices of features in continuous splits
            cont_thresholds (ndarray): threshold values in continuous splits
            cont_directions (ndarray): <= (True) or > (False) direction in continuous splits
            catg_feature_indices (ndarray): indices of features in categorical splits
            catg_sets (tuple): categorical valid sets
        """
        # Canonicalize by deleting redundant splits, keeping the tightest valid sets
        (self.cont_feature_indices, self.cont_thresholds,
         self.cont_directions) = _canonicalize_continuous(
            np.asarray(cont_feature_indices, dtype=np.int32),
            np.asarray(cont_thresholds, dtype=np.float64),
            np.asarray(cont_directions, dtype=bool))
        self.catg_feature_indices, self.catg_sets = _canonicalize_categorical(
            np.asarray(catg_feature_indices, dtype=np.int32), catg_sets)

        # Construct (# categorical splits, max categorical cardinality)-shape table
        # so later operations can quickly gather which samples are in which categories
        self._build_membership_table()

        # Canonical hashable identity key
        self._key = (
            self.cont_feature_indices.tobytes(),
            self.cont_thresholds.tobytes(),
            self.cont_directions.tobytes(),
            self.catg_feature_indices.tobytes(),
            tuple(tuple(sorted(s)) for s in self.catg_sets),
        )
        self._hash = hash(self._key)

    def __hash__(self) -> int:
        """Return the rule's precomputed canonical-structure hash (int)."""
        return self._hash

    def __len__(self) -> int:
        """Return the total number of splits (continuous plus categorical)."""
        return len(self.cont_feature_indices) + len(self.catg_feature_indices)

    def __eq__(self, other: object) -> bool:
        """
        Compare rules by canonical split structure.

        Args:
            other (object): the object to compare against.

        Returns:
            bool: True iff other is a Rule with an identical canonical key;
                NotImplemented if other is not a Rule.
        """
        if not isinstance(other, Rule):
            return NotImplemented
        return self._hash == other._hash and self._key == other._key

    def get_splits(self) -> list:
        """
        Splits as (kind, feature, valid_set) tuples, continuous first then
        categorical (for local-search bookkeeping).

        Each tuple is one split:
            continuous  -> (KIND_CONTINUOUS, feature, (threshold, direction))
            categorical -> (KIND_CATEGORICAL, feature, category_set)
        where ``direction`` is True for "<=" (else ">") and ``category_set`` is the
        frozenset of admitted categories.

        Returns:
            list: one (kind, feature, valid_set) tuple per split.
        """
        splits = [
            (KIND_CONTINUOUS, int(self.cont_feature_indices[k]),
             (float(self.cont_thresholds[k]), bool(self.cont_directions[k])))
            for k in range(len(self.cont_feature_indices))
        ]
        splits += [
            (KIND_CATEGORICAL, int(self.catg_feature_indices[k]), self.catg_sets[k])
            for k in range(len(self.catg_feature_indices))
        ]
        return splits

    @staticmethod
    def from_splits(splits):
        """
        Build a Rule from get_splits-form (kind, feature, valid_set) tuples -- the
        inverse of get_splits -- partitioning into the continuous and categorical
        blocks (re-canonicalized on build).

        Args:
            splits: an iterable of (kind, feature, valid_set) tuples, where
                valid_set is (threshold, direction) for KIND_CONTINUOUS or the
                category set for KIND_CATEGORICAL.

        Returns:
            Rule: the rule holding those splits.
        """
        cont_features, cont_thresholds, cont_directions = [], [], []
        catg_features, catg_sets = [], []
        for kind, feature, valid_set in splits:
            if kind == KIND_CONTINUOUS:
                threshold, direction = valid_set
                cont_features.append(feature)
                cont_thresholds.append(threshold)
                cont_directions.append(direction)
            else:
                catg_features.append(feature)
                catg_sets.append(valid_set)
        return Rule(
            np.array(cont_features, dtype=np.int32),
            np.array(cont_thresholds, dtype=np.float64),
            np.array(cont_directions, dtype=bool),
            np.array(catg_features, dtype=np.int32),
            tuple(catg_sets),
        )

    @staticmethod
    def drop_vacuous_splits(splits, X, rng=None) -> list:
        """
        Drop every split whose removal leaves the conjunction's activation on X unchanged.

        Args:
            splits (list): the splits in get_splits form (kind, feature, valid_set).
            X (ndarray): the data whose activation must be preserved.
            rng (Generator | None): random source for the scan order, or None for
                an in-order (deterministic) scan.

        Returns:
            list: the retained splits (>= 1) with vacuous ones removed.
        """
        splits = list(splits)
        if len(splits) <= 1:
            return splits

        # Get split activations
        columns = [Rule.from_splits([split]).apply(X) for split in splits]
        
        # Delete splits until activation changes
        changed = True
        while changed and len(splits) > 1:
            changed = False
            full = np.logical_and.reduce(columns)
            order = rng.permutation(len(splits)) if rng is not None else range(len(splits))
            for k in (int(idx) for idx in order):
                others = np.logical_and.reduce(columns[:k] + columns[k + 1:])
                if np.array_equal(others, full):        # split k adds no discrimination
                    del splits[k]
                    del columns[k]
                    changed = True
                    break
        return splits

    # ----- JSON (dict) representation -----

    def to_dict(self) -> dict:
        """
        JSON-serializable dict of the rule's splits (the inverse is from_dict).
        ``continuous`` splits are {feature, threshold, direction}.
        ``categorical`` splits are {feature, categories}.

        Returns:
            dict: {"continuous": [...], "categorical": [...]} split lists.
        """
        # Cast a category member to a JSON-native scalar (numpy int/float code ->
        # Python int/float; original labels pass through), so json.dump does not
        # choke on numpy scalar types. Only used here.
        def json_member(member):
            if isinstance(member, (bool, np.bool_)):
                return bool(member)
            if isinstance(member, (int, np.integer)):
                return int(member)
            if isinstance(member, (float, np.floating)):
                return float(member)
            return member

        return {
            "continuous": [
                {"feature": int(self.cont_feature_indices[k]),
                 "threshold": float(self.cont_thresholds[k]),
                 "direction": bool(self.cont_directions[k])}
                for k in range(len(self.cont_feature_indices))
            ],
            "categorical": [
                {"feature": int(self.catg_feature_indices[k]),
                 "categories": [json_member(member)
                                for member in sorted(self.catg_sets[k], key=_member_sort_key)]}
                for k in range(len(self.catg_feature_indices))
            ],
        }

    @staticmethod
    def from_dict(data: dict):
        """
        Reconstruct a Rule from a to_dict() mapping (re-canonicalized on build).

        Args:
            data (dict): a Rule.to_dict() mapping with "continuous" and
                "categorical" split lists.

        Returns:
            Rule: the reconstructed, canonicalized rule.
        """
        continuous = data.get("continuous", [])
        categorical = data.get("categorical", [])
        return Rule(
            np.array([s["feature"] for s in continuous], dtype=np.int32),
            np.array([s["threshold"] for s in continuous], dtype=np.float64),
            np.array([s["direction"] for s in continuous], dtype=bool),
            np.array([s["feature"] for s in categorical], dtype=np.int32),
            tuple(frozenset(s["categories"]) for s in categorical),
        )

    def relabel_categories(self, category_maps: dict):
        """
        Return a copy with categorical codes replaced by their original labels.

        Args:
            category_maps (dict): {feature -> labels}, where ``labels`` maps a
                category code to its source label. Features absent from the map,
                and all continuous splits, keep their codes unchanged.

        Returns:
            Rule: a copy with relabeled categorical sets (self if the rule has no
                categorical splits).
        """
        # If no categorical splits, return self
        if len(self.catg_feature_indices) == 0:
            return self

        # Relabel each categorical split's set (features absent from the map keep codes)
        new_sets = []
        for k, feature in enumerate(self.catg_feature_indices):
            labels = category_maps.get(int(feature))
            members = self.catg_sets[k]
            new_sets.append(members if labels is None
                            else frozenset(labels[code] for code in members))
        return Rule(self.cont_feature_indices, self.cont_thresholds,
                    self.cont_directions, self.catg_feature_indices, tuple(new_sets))

    # ----- display -----

    def to_string(
        self,
        feature_names=None,
        category_labels=None,
        threshold_format: str = "{:g}",
    ) -> str:
        """
        Human-readable conjunction, splits ordered by feature index, e.g.
        "[age <= 2] & [score > 3] & [color in {blue, green, red}]".

        Args:
            feature_names: optional sequence mapping feature index -> column name;
                defaults to "x_<index>".
            category_labels: optional dict {feature_index: code->label sequence}
                (e.g. a dataset's category_maps) mapping each integer category code
                back to its source label; features absent from the dict keep their
                codes. Continuous splits ignore it.
            threshold_format (str): str.format template for continuous thresholds.

        Returns:
            str: the splits joined by " & " (ordered by feature index), or
                "[always true]" for the empty rule.
        """
        # Readable name of a feature (real column name if provided, else x_<index>)
        def name_of(feature: int) -> str:
            return f"x_{feature}" if feature_names is None else str(feature_names[feature])

        # Render one category member: its source label if resolvable, else the code
        # (integral codes without a trailing '.0'). Only used here.
        def member_label(member, labels):
            if labels is not None:
                try:
                    return str(labels[int(member)])
                except (TypeError, ValueError, IndexError):
                    pass
            if isinstance(member, (int, np.integer)):
                return str(int(member))
            if isinstance(member, (float, np.floating)) and float(member).is_integer():
                return str(int(member))
            return str(member)

        # Collect continuous splits
        pieces: list[tuple[int, str]] = []
        for k in range(len(self.cont_feature_indices)):
            feature = int(self.cont_feature_indices[k])
            relation = "<=" if bool(self.cont_directions[k]) else ">"
            threshold = threshold_format.format(float(self.cont_thresholds[k]))
            pieces.append((feature, f"[{name_of(feature)} {relation} {threshold}]"))

        # Collect categorical splits
        for k in range(len(self.catg_feature_indices)):
            feature = int(self.catg_feature_indices[k])
            labels = None if category_labels is None else category_labels.get(feature)
            members = sorted(self.catg_sets[k], key=_member_sort_key)
            rendered = ", ".join(member_label(member, labels) for member in members)
            pieces.append((feature, f"[{name_of(feature)} in {{{rendered}}}]"))

        # Empty rule renders as always-true; otherwise join splits ordered by feature
        if not pieces:
            return "[always true]"
        pieces.sort(key=lambda piece: piece[0])
        return " & ".join(text for _feature, text in pieces)

    # ----- application -----

    def apply(self, X: ndarray) -> ndarray:
        """
        Evaluate the rule's activation on each sample.

        Args:
            X (ndarray): (n_samples, n_features) feature matrix.

        Returns:
            ndarray: (n_samples,) bool, True where every split is satisfied
                (all-True for the empty rule).
        """
        return self.apply_splits(X).all(axis=1)

    def apply_splits(self, X: ndarray) -> ndarray:
        """
        Per-split satisfaction of the rule on each sample.

        Args:
            X (ndarray): (n_samples, n_features) feature matrix.

        Returns:
            ndarray: (n_samples, n_splits) bool, continuous columns then
                categorical; column k is True where split k is satisfied.
        """
        # Apply continuous splits
        blocks = []
        if len(self.cont_feature_indices):
            satisfied = X[:, self.cont_feature_indices] <= self.cont_thresholds
            blocks.append(satisfied == self.cont_directions)

        # Apply categorical splits
        if len(self.catg_feature_indices):
            blocks.append(self._apply_categorical(X))

        # Edge case for the empty rule (no splits)
        if not blocks:
            return np.ones((X.shape[0], 0), dtype=bool)
        return np.hstack(blocks) if len(blocks) > 1 else blocks[0]

    def _apply_categorical(self, X: ndarray) -> ndarray:
        """
        Per-split satisfaction of the categorical splits.
        Integer-coded sets use the membership-table gather (codes outside the
        table map False).
        Label-valued sets use np.isin per split, so unseen labels likewise map False.

        Args:
            X (ndarray): (n_samples, n_features) feature matrix.

        Returns:
            ndarray: (n_samples, n_catg) bool per-categorical-split satisfaction.
        """
        # If a membership table exists, gather satisfaction by integer code
        if self._membership is not None:
            codes = X[:, self.catg_feature_indices].astype(np.intp)
            in_range = (codes >= 0) & (codes < self._membership.shape[1])
            gathered = self._membership[np.arange(codes.shape[1]), np.where(in_range, codes, 0)]
            return gathered & in_range

        # Otherwise test membership per split against label-valued sets
        out = np.empty((X.shape[0], len(self.catg_feature_indices)), dtype=bool)
        for k, feature in enumerate(self.catg_feature_indices):
            out[:, k] = np.isin(X[:, feature], list(self.catg_sets[k]))
        return out

    def _build_membership_table(self) -> None:
        """
        Build the boolean (n_catg, max_code + 1) table marking each set's members,
        so integer-coded categorical apply is one fancy-index gather. Set to None
        for label-valued sets, which can't index a table.
        """
        self._membership = None
        members = [m for s in self.catg_sets for m in s]
        if members and all(isinstance(m, (int, np.integer)) and m >= 0 for m in members):
            table = np.zeros((len(self.catg_sets), max(members) + 1), dtype=bool)
            for k, category_set in enumerate(self.catg_sets):
                for code in category_set:
                    table[k, code] = True
            self._membership = table


def _member_sort_key(member):
    """
    Sort key giving a numeric-aware, type-safe ordering of categorical members.

    A category set may mix integer codes with string labels, which Python 3
    cannot compare directly (int < str raises), and numeric codes sort wrong
    lexicographically ("10" < "2"). Bucketing numerics (0, float) ahead of
    non-numerics (1, str) both avoids the TypeError and orders codes 2 < 10.
    Shared by Rule.to_dict and Rule.to_string, so it stays module-level.

    Args:
        member: a categorical set member (numeric code or label).

    Returns:
        tuple: (0, float(member)) if numeric, else (1, str(member)).
    """
    try:
        return (0, float(member))
    except (TypeError, ValueError):
        return (1, str(member))


def _canonicalize_continuous(
    features:   ndarray,
    thresholds: ndarray,
    directions: ndarray,
) -> tuple:
    """
    Reduce continuous splits to canonical form: per (feature, direction) keep the
    tightest threshold (smallest for "<=", largest for ">"); sort splits by
    (feature, direction).

    Args:
        features (ndarray): int feature index per split.
        thresholds (ndarray): float threshold per split.
        directions (ndarray): bool direction per split (True for "<=").

    Returns:
        tuple: (out_features int32,
                out_thresholds float64,
                out_directions bool),
            one entry per surviving (feature, direction).
    """
    tightest: dict = {}
    for k in range(len(features)):
        key = (int(features[k]), bool(directions[k]))
        threshold = float(thresholds[k])
        if key not in tightest:
            tightest[key] = threshold
        elif key[1]:
            tightest[key] = min(tightest[key], threshold)
        else:
            tightest[key] = max(tightest[key], threshold)
    ordered = sorted(tightest.items())
    out_features = np.fromiter((k[0] for k, _ in ordered), dtype=np.int32, count=len(ordered))
    out_directions = np.fromiter((k[1] for k, _ in ordered), dtype=bool, count=len(ordered))
    out_thresholds = np.fromiter((v for _, v in ordered), dtype=np.float64, count=len(ordered))
    return out_features, out_thresholds, out_directions


def _canonicalize_categorical(features: ndarray, category_sets: tuple) -> tuple:
    """
    Reduce categorical splits to canonical form: intersect the sets of splits on
    the same feature; splits sorted by feature.

    Args:
        features (ndarray): int feature index per categorical split.
        category_sets (tuple): the admitted category set per split.

    Returns:
        tuple: (out_features int32,
                out_sets tuple[frozenset]),
            one entry per distinct feature.
    """
    intersected: dict = {}
    for k in range(len(features)):
        feature = int(features[k])
        category_set = frozenset(category_sets[k])
        intersected[feature] = (category_set if feature not in intersected
                                else intersected[feature] & category_set)
    ordered = sorted(intersected.items())
    out_features = np.fromiter((f for f, _ in ordered), dtype=np.int32, count=len(ordered))
    return out_features, tuple(s for _, s in ordered)
