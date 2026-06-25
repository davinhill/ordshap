# OrdShap: Feature Position Importance for Sequential Black-Box Models

This repository contains the official implementation of **OrdShap**, a model-agnostic explanation method for sequential black-box models.

> **OrdShap: Feature Position Importance for Sequential Black-Box Models**
> Davin Hill, Brian L. Hill, Aria Masoomi, Vijay S. Nori, Robert E. Tillman, Jennifer Dy
> *Advances in Neural Information Processing Systems (NeurIPS), 2025*
> [[Paper (arXiv:2507.11855)]](https://arxiv.org/abs/2507.11855)

<p align="center">
  <img src="figures/ordshap_summary.png" width="100%" alt="OrdShap overview: (A) a tokenized sequence is the input, (B) the model is evaluated over sampled permutations and subsets, and (C) the results are summarized into OrdShap-VI (value importance) and OrdShap-PI (position importance).">
</p>

## Overview

Standard feature-attribution methods (e.g. SHAP, LIME) tell you *how much* a feature contributed to a prediction, but for **sequential** models — text, clinical event sequences, time series — they ignore an important question: does the model care about *where* a feature appears in the sequence?

OrdShap disentangles these two effects by measuring how a model's output changes as features are permuted to different positions. It produces two complementary scores per feature:

- **OrdShap-VI (Value Importance)** — the contribution of a feature's *value*, averaged over positions. This behaves like a standard Shapley value.
- **OrdShap-PI (Position Importance)** — how much a feature's contribution *changes with its position* in the sequence. A large positive/negative PI means the model is sensitive to where that feature occurs.

The sampling implementation additionally returns the full **gamma matrix** `γ`, where `γ[i, l]` is the importance of feature `i` when placed at position `l`.

## Installation

```bash
# Option 1: conda (recommended)
conda env create -f environment.yml
conda activate ordshap

# Option 2: pip
pip install -r requirements.txt
```

Then run code from the repository root so the `ordshap` and `shared_utils` packages are importable (or `pip install -e .` if you add a setup file). The core method depends only on `numpy`, `scipy`, `scikit-learn`, `pandas`, `torch`, and `shap`.

## Quick Start

> 🚧 **Under construction:** a runnable, self-contained example notebook (`example.ipynb`), using a tiny synthetic model so you can try OrdShap in a few seconds with no datasets or pretrained models to download, is coming soon.

The only thing you need to supply is a **value function**: a callable that takes a batch of samples (a NumPy array of shape `n × d`) and returns model outputs (shape `n × 1`).

```python
import numpy as np
from ordshap.ordshap_v2 import ordshap

# 1. Define a value function: (n x d) numpy array -> (n x 1) numpy array.
#    Here, later positions in the sequence matter more.
def model_f(x):
    x = np.asarray(x, dtype=float)
    pos_weights = np.linspace(0.1, 1.0, x.shape[1])
    return (x * pos_weights).sum(axis=1, keepdims=True)

# 2. Pick a sample to explain (1 x d) and a baseline / null value (1 x d).
sample   = np.random.randn(1, 5)
baseline = np.zeros((1, 5))

# 3. Explain.
explainer = ordshap(model=model_f, data=baseline)
ordshap_pi, ordshap_vi = explainer.explain(sample, n_perm_samples=1000)

print("OrdShap-PI (position importance):", ordshap_pi.ravel())
print("OrdShap-VI (value importance):   ", ordshap_vi.ravel())
```

## Two Algorithms

The paper presents two algorithms for computing OrdShap. Both return OrdShap-PI and OrdShap-VI; choose based on your model and feature count.

### 1. Least-Squares Algorithm — [`ordshap/ordshap_v2.py`](ordshap/ordshap_v2.py)

Efficient regression-based estimator built on top of KernelSHAP (syntax follows [shap/shap](https://github.com/shap/shap)).

```python
from ordshap.ordshap_v2 import ordshap

explainer = ordshap(model=value_fn, data=baseline)   # baseline: 1 x d null values
ordshap_pi, ordshap_vi = explainer.explain(sample, n_perm_samples=1000)  # sample: 1 x d
```

| Argument | Description |
|---|---|
| `model` | Callable mapping an `n × d` array to an `n × 1` array. |
| `data` | `1 × d` array of baseline / null feature values. |
| `n_perm_samples` | Number of position permutations to sample (default `1000`). |

Returns `(ordshap_pi, ordshap_vi)`.

### 2. Sampling Algorithm — [`ordshap/ordshap_sampling.py`](ordshap/ordshap_sampling.py)

Monte-Carlo estimator that also returns the full gamma matrix.

```python
from ordshap.ordshap_sampling import ordshap_sampling

explainer = ordshap_sampling(
    value_function=value_fn,
    baseline=0,            # scalar, 1 x d array, or 'mean' (samples from `dataset`)
    m=1000,                # number of sampling iterations
    n_perm_samples=100,    # permutations sampled per iteration
    batch_size=1000,       # set >= m; forward-pass batch size
)
gamma, ordshap_pi, ordshap_vi = explainer.explain(sample)
# gamma:      d x d matrix, gamma[i, l] = importance of feature i at position l
# ordshap_pi: length-d vector of position importances
# ordshap_vi: length-d vector of value importances
```

> **Note:** set `batch_size >= m`.

## Reproducing the Experiments

The experiment scripts live under [`Tests/`](Tests). All experiments first generate and cache a set of explanations for each explainer, then analyze them.

#### Test models and explainers
- [`Tests/test_models/model_list.py`](Tests/test_models/model_list.py) — wrappers that reconfigure each model's input/output for the explainers.
- [`Tests/test_models/explainer_list.py`](Tests/test_models/explainer_list.py) — wrappers for OrdShap and the baseline explainers (KernelSHAP, LIME, LOCO, Integrated Gradients, DeepLift, random).

#### Generate explanations
[`Tests/calc_exps.py`](Tests/calc_exps.py) computes explanations for: `ordshap`, `ordshap_sampling`, `kernelshap`, `lime`, `loco`, `random`, `ig`, `deeplift`.

#### Analyze
- [`Tests/a_qualitative/`](Tests/a_qualitative) — qualitative example (Section 6.3).
- [`Tests/b_AUC/`](Tests/b_AUC) — quantitative experiments (Section 6.1).
- [`Tests/c_synthetic/`](Tests/c_synthetic) — synthetic experiment (Section 6.2).

### Pretrained models / datasets

The trained model weights and tokenizers are not redistributed here. To recreate them:

**eICU / MIMIC-III (Length-of-Stay & Mortality tasks)**
1. Download the dataset from PhysioNet: [eICU](https://physionet.org/content/eicu-crd/2.0/) · [MIMIC-III](https://physionet.org/content/mimiciii/1.4/).
2. Download [DescEmb](https://github.com/hoon9405/DescEmb).
3. Follow the DescEmb preprocessing and training steps for the `NV` value option and the `Length-of-stay>3` and `Mortality` tasks.

**IMDB (Sentiment)**
- Uses the pretrained BERT sequence classifier for IMDB sentiment analysis from Hugging Face.

## Citation

If you find OrdShap useful in your research, please cite:

```bibtex
@article{hill2026ordshap,
  title={OrdShap: Feature Position Importance for Sequential Black-Box Models},
  author={Hill, Davin and Hill, Brian and Masoomi, Aria and Nori, Vijay and Tillman, Robert and Dy, Jennifer},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  pages={123193--123232},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
