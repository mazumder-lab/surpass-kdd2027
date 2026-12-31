# Sum-of-Rules Pareto Set Search (SURPASS)

This is the SURPASS implementation used in the paper "Computing an Accuracy-Complexity Tradeoff Frontier of Sum-of-Rules Models". Read the [preprint](https://arxiv.org/abs/2612.11962v1).

This repository is not maintained. It is an artifact associated with the paper.

> [!IMPORTANT]
> For the up-to-date package, documentation, and usage examples, see [github.com/mazumder-lab/surpass-sum-of-rules](https://github.com/mazumder-lab/surpass-sum-of-rules).

## Citation

```bibtex
@misc{surpass2026,
  title         = {Computing an Accuracy-Complexity Tradeoff Frontier of Sum-of-Rules Models},
  author        = {Lyu, George and Shim, Youngjae and Cortez, Paulo and Mazumder, Rahul},
  year          = {2026},
  eprint        = {2612.11962},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.11962},
  note          = {Accepted at KDD 2027}
}
```

## Requirements

- Python 3.10 or newer
- `numpy`

## Contents

The entry point is the `Surpass` class in `surpass.py`. After `Surpass(...).fit(X, y)`, `frontier_.models` holds the nondominated sum-of-rules models.

| File | Description |
| --- | --- |
| `surpass.py` | Multi-objective genetic algorithm that drives the search |
| `sor.py` | Linear predictor over a list of rules |
| `rule.py` | Conjunction of binary splits |
| `loss_functions.py` | Per-sample losses (`LinearRegression`, `LogisticRegression`) |
| `complexity.py` | Complexity objectives that penalize rules |
| `dfo.py` | Discrete first-order descent (iterative hard thresholding) for selecting rules |
| `rule_reoptimize.py` | Local split search for rule reoptimization |
| `rule_population.py` | Deduplicated rule pool with cached complexity penalties |
| `sor_population.py` | Population of models with NSGA-II ranking and selection |
| `objective_weights.py` | Per-generation objective-weight selection |
| `population_initializer.py` | Initial population seeding |
| `feature_encoding.py` | Encoding of continuous and categorical features |
| `training_history.py` | Per-generation training history |
| `frontier_io.py` | Save and reload a frontier of models as JSON |

Code assisted by Anthropic Claude Opus.