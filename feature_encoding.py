"""
Feature encoding for Surpass: maps a raw (pandas or numpy) design matrix to the
float32 code matrix the algorithm operates on.

Categorical columns (declared, or inferred from non-numeric values) are
converted to contiguous integer codes 0..C-1. Continuous columns are cast to
float32. The per-column categorical code-to-label arrays are returned so the
final rules can be relabeled back to their original categories.
"""

import numpy as np
from numpy import ndarray

from rule import KIND_CONTINUOUS, KIND_CATEGORICAL
from sor import SumOfRules


def column_is_numeric(column: ndarray) -> bool:
    """
    Whether a column holds numeric values.

    Object arrays of numbers count as numeric (a mixed-dtype input boxes numbers
    as object), so numericness is tested by attempting a float64 cast.

    Args:
        column (ndarray): one raw feature column.

    Returns:
        bool: True if the column is numeric (castable to float64).
    """
    if np.issubdtype(column.dtype, np.number):
        return True
    try:
        column.astype(np.float64)
        return True
    except (ValueError, TypeError):
        return False


def encode_features(X, feature_kinds_arg: list | None) -> tuple:
    """
    Encode each column of X to a float32 array of codes.

    Categorical columns (declared via feature_kinds_arg, or inferred from
    non-numeric values when it is None) are converted to contiguous int codes
    0..C-1. Continuous columns are cast straight to float32.

    Args:
        X: a pandas DataFrame or 2D array-like of raw features.
        feature_kinds_arg (list | None): per-column "continuous"/"categorical",
            or None to infer (numeric -> continuous, else categorical).

    Returns:
        tuple: (X_codes (n, p) float32,
                feature_kinds (p,) int8 of KIND_CONTINUOUS / KIND_CATEGORICAL,
                category_maps dict {column -> code->label array}).
    """
    # Split into columns (if pandas, else numpy)
    if hasattr(X, "iloc"):
        columns = [X.iloc[:, j].to_numpy() for j in range(X.shape[1])]
    else:
        array = np.asarray(X)
        columns = [array[:, j] for j in range(array.shape[1])]

    # Encode each column, recording category labels for end-of-run relabeling
    feature_kinds = np.empty(len(columns), dtype=np.int8)
    category_maps: dict = {}
    encoded = []
    for j, column in enumerate(columns):
        column = np.asarray(column)
        declared_categorical = (feature_kinds_arg is not None
                                and feature_kinds_arg[j] == "categorical")
        if declared_categorical or (feature_kinds_arg is None
                                    and not column_is_numeric(column)):
            labels, codes = np.unique(column, return_inverse=True)
            category_maps[j] = labels
            encoded.append(codes.astype(np.float32))
            feature_kinds[j] = KIND_CATEGORICAL
        else:
            encoded.append(column.astype(np.float32))
            feature_kinds[j] = KIND_CONTINUOUS
    return np.column_stack(encoded), feature_kinds, category_maps


def relabel_models(models: list, category_maps: dict, loss) -> list:
    """
    Map categorical codes in every rule back to their original labels
    so that the returned models predict on the original feature values.

    Args:
        models (list): SumOfRules with integer-coded categorical splits.
        category_maps (dict): {column -> code->label array} from encode_features.
        loss: the Loss to attach to the rebuilt models.

    Returns:
        list: the relabeled SumOfRules (the input list unchanged when
            category_maps is empty).
    """
    if not category_maps:
        return list(models)
    return [SumOfRules([rule.relabel_categories(category_maps) for rule in model.rules],
                       model.coef, model.intercept, loss=loss)
            for model in models]
