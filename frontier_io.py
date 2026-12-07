"""
Save and reload a sum-of-rules frontier (a list of SumOfRules) as JSON, so a
frontier can be persisted and rebuilt anywhere.
{
    "loss_function": "LinearRegression" | "LogisticRegression",
    "models": [ SumOfRules.to_dict(), ... ]     # {intercept, rules:[{coefficient, rule}]}
}

The loss function name fixes the output link (identity for LinearRegression,
sigmoid for LogisticRegression).
"""

import json
from pathlib import Path

from sor import SumOfRules
from loss_functions import LinearRegression, LogisticRegression

FILENAME = "frontier_models.json"

# Loss classes keyed by class name for reconstruction.
_LOSS_BY_NAME = {cls.__name__: cls for cls in (LinearRegression, LogisticRegression)}


def _loss_from_name(name):
    """
    Instantiate a Loss from its class name (as stored in ``loss_function``).

    Args:
        name (str): a loss class name, e.g. "LinearRegression" or
            "LogisticRegression".

    Returns:
        Loss: a fresh instance of the named loss class.

    Raises:
        ValueError: if ``name`` is not a known saveable loss.
    """
    try:
        return _LOSS_BY_NAME[name]()
    except KeyError:
        raise ValueError(
            f"Unknown loss_function {name!r}; expected one of {sorted(_LOSS_BY_NAME)}.") from None


def save_frontier_models(
    models,
    directory=".",
    filename=FILENAME,
):
    """
    Write a SumOfRules frontier to ``directory/filename``.

    Args:
        models: the SumOfRules frontier to save; they must share one loss, whose
            class name is recorded as the file's loss_function. Order is preserved.
        directory: destination folder (created if needed; defaults to the current
            directory).
        filename: output file name (defaults to frontier_models.json).

    Returns:
        Path: the pathlib.Path written.
    """
    # A recast with no loss object (the baseline trials, whose native links differ) is stored as
    # null and reloads with loss=None: the rules and coefficients are exact, only predict()'s link
    # is unset.
    loss_function = (type(models[0].loss).__name__
                     if models and models[0].loss is not None else None)
    payload = {
        "loss_function": loss_function,
        "models": [model.to_dict() for model in models],
    }
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    return path


def load_frontier_models(path):
    """
    Reload a frontier_models.json into a list of SumOfRules.
    The loss is rebuilt from the stored loss_function name.

    Args:
        path: path to a file written by save_frontier_models.

    Returns:
        list: the reconstructed SumOfRules.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = payload["models"]
    name = payload["loss_function"]
    loss = _loss_from_name(name) if entries and name is not None else None
    return [SumOfRules.from_dict(entry, loss=loss) for entry in entries]
