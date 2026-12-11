# POME: Learning partially observed mixed-type data embeddings 
![Tests](https://github.com/bionetslab/POME/actions/workflows/tests.yaml/badge.svg)
![Coverage Status](./coverage.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![PyPI](https://img.shields.io/pypi/v/pome-py?color=orange)

<p align="center">
  <img width="400" height="410" alt="POME_logo-01" src="https://github.com/user-attachments/assets/67f3d5a0-da8e-4cf0-afec-c12efd4a4b14" />
</p>

POME is a graph-based representation-learning method for heterogeneous datasets that incorporates missingness structures into the computation of low-dimensional sample and variable embeddings. It is applicable to any tabular datasets consisting of both numeric- and categorical-type features, where missing data patterns are supposed to be taken into account.

## Installation
POME is implemented as a Python package and is easily installable from PyPI by running
```
pip install pome-py
```
or locally from this repository by running
```
pip install .
```

## Input format
POME expects input data to be given in the form of a pandas dataframe object, with rows representing variables/features and columns representing samples. Missing data needs to be encoded by a unique numerical value. Furthermore, POME expects one column storing datatypes of the respective variables. An example dataset could have the following structure, with e.g. value -99 encoding missing data:
| | **Sample1** | **Sample2** | **Sample3** | **Type**
|----------|----------|----------|--------|----------|
| **VariableA**   | 0   | 1   | -99 | cat | 
| **VariableB**   | 3.14   | -0.1   | 2.5 | numerical |
| **VariableC**   | 0.3    | 1.2   | -99 | numerical |
| **VariableD**   | 1    | 0   | 2 | cat |

## Minimal working example
POME's core functionality is integrated into its `Embedder` class, which handles input transformation, training and output generation. A typical such workflow looks as follows:
```python
import pandas as pd
from pome import Embedder

if __name__ == "__main__":
    # Load data and set parameters.
    example_df = pd.read_csv("example.csv", index_col=0)
    NA_ENCODING = -99.0
    DIMENSION = 16
    DEVICE = "cpu"
    # Initialize embedding object with parameters.
    embedder = Embedder(epochs=100, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=True)
    # Fit embedding object to dataset.
    embedder.fit(example_df)
    # Output stores low-dimensional embeddings for samples and variables.
    sample_embeddings, variable_embeddings, _ , _ = embedder.get_embeddings()
    print("Computed sample embeddings: \n", sample_embeddings)
    imputed_df = embedder.impute_all(na_value=NA_ENCODING)
    print("Imputed data: \n", imputed_df)
```

## Embedding unseen samples
Once fitted, POME can embed new samples that were not part of the training data using the frozen trained encoder, without any retraining. When new samples are the goal, set `inductive=True`: early stopping on held-out samples then selects how many of the 2,000 budget epochs are trained:
```python
from pome import Embedder, make_deterministic

embedder = Embedder(na_encoding=-99.0, embedding_dimension=16, inductive=True)
embedder.fit(train_df)                        # CV early stopping, then training on all samples
print(embedder.num_epochs)                    # selected number of epochs
new_embeddings = embedder.transform(test_df)  # frozen encoder, no retraining
```

## Parameters

POME's Embedder class allows for the specification of the following parameters:

### Core
- `embedding_dimension : int = 32`: Specifies the number of dimensions of the sample & variable embeddings learned by POME.
- `epochs : int = None`: Number of training epochs. `None` uses the default budget of 2,000 epochs (transductive and inductive).
- `device : str = "cpu"`: Specifies whether to train on CPU ("cpu") or GPU ("cuda").
- `layer_type : str = None`: GNN layer of the encoder - `"GAT"`, `"GCN"` or `"SAGE"` (PyG defaults each; GraphSAGE with mean aggregation). `None` uses `"GAT"` with `inductive=True`, where it gave the best embeddings for unseen samples, and `"SAGE"` otherwise (transductive embedding and imputation).

### Training stability
POME trains so that repeated runs (different seeds) yield nearly identical embeddings. The encoding table is initialized from the spectral embedding of the bipartite sample-value graph (deterministic, from a degree-normalized SVD), and its sample and value rows stay fixed at this initialization. The variable encodings e_j are learned but anchored to their spectral initialization. The output geometry is anchored to its leading spectral components, and the learning rate decays to zero.
- `variable_anchor_weight : float = 0.1`: Penalty `w * mean_j ||e_j - e_j_init||^2` keeping the learned variable encodings e_j near their spectral initialization; `0` learns them freely (not reproducible across seeds), `float("inf")` keeps them fixed.
- `gram_anchor_weight : float = 10.0`: Weight of the penalty pulling the pairwise cosine similarities of the sample embeddings towards those of the spectral reference; `0` disables it.
- `gram_reference_components : int = 8`: Number of leading spectral components forming that reference (`None` = all `embedding_dimension` components). Few components keep the dominant group structure and thus cluster separation.
- `lr_schedule : str = "cosine"`: Learning-rate schedule - `"cosine"` or `"linear"` decay to zero, or `"constant"` (POME ≤ 1.2).
- `negatives : str = "sampled"`: Negatives of the link-prediction loss - one sampled alternative value per positive pair and epoch (`"sampled"`), or all alternative values with equal weight (`"all"`, deterministic loss).
- `efficient : str = "memory"`: Storage of the negative edges. `"memory"` (default) builds them per epoch from a compact pool; `"runtime"` precomputes them for all epochs, which needs about 3.4x more GPU memory and is slower. Both give identical fits on CPU; on GPU the random negatives differ, so use `"runtime"` only to reproduce GPU fits made with POME before December 2026.

### Data handling
- `type_column : str = "type"`: Name of the column storing the variable types.
- `na_encoding : float = -99.0`: The float encoding value of missing data. Actual `NaN` entries are not supported and raise.
- `discretization_type : str = "z"`: How continuous variables are binned - `"z"` (z-score bins) or `"nonlinear"` (signed-power bins).
- `bins_per_continuous : int = 15`: Number of bins per continuous variable. With `"z"` discretization, only 3, 7, 11 and 15 are supported; other values raise.

### Imputation
- `enable_imputation : bool = False`: Set this to true if you want to use POME for imputation after training. It has to be set at construction time.

### Inductive mode
`transform()` works after any fit. With `inductive=True`, `fit()` first selects the number of training epochs by a sample-holdout cross-validation: the folds hold out whole samples, and every `cv_eval_every` epochs the held-out samples are embedded exactly like `transform()` does and scored by their link-prediction ROC-AUC (observed vs. alternative values of each variable), averaged over the folds. Classical early stopping on this AUC, smoothed by an exponential moving average, selects the epoch of the best smoothed AUC; the final model is then trained on all samples for that many epochs (`num_epochs`; the per-check AUCs are in `_cv_trace`). Among the label-free criteria we compared (held-out link loss or AUC, raw or smoothed; held-out effective rank; the train-vs-held-out effective-rank gap of POME ≤ 1.4; a shorter fixed budget; the full budget), this rule had the lowest downstream linear-probing regret on unseen samples (3 datasets, embedding sizes 16/32/64, 10 splits), although the best rules were close; its defaults were tuned there. The CV roughly adds the cost of training up to the stopping epoch once per fold.
- `inductive : bool = False`: Inductive mode: default budget of 2,000 epochs (when `epochs` is not set) and CV early stopping. It also switches the default encoder layer to GAT (`layer_type=None`).
- `early_stopping : bool = True`: Use the CV early stopping in inductive mode; `False` trains the full budget.
- `cv_folds : int = 3`, `cv_eval_every : int = 10`, `cv_seed : int = 42`: Number of CV folds, epochs between checks, and the seed of the fold split and the folds' negative sampling.
- `stopping_tol : float = 0.01`, `stopping_patience : int = 3`, `stopping_smoothing : float = 0.3`: A check improves on the best smoothed AUC only if it is higher by more than `stopping_tol` (absolute); the CV stops after `stopping_patience` checks without improvement. `stopping_smoothing` is the weight of the newest check in the moving average.

### Checkpointing & monitoring
All of these are disabled by default and add no cost to the training loop when unused.
- `file_name : str = None`, `output_path : str = None`: Filename prefix and output directory for saved artifacts.
- `epoch_checkpoints : int = -1`: Dump the whole fitted embedder via joblib every N epochs. Requires `file_name`.
- `embedding_csv_epochs : int = -1`: Write the current sample, variable and bin embeddings to CSV every N epochs.
- `epoch_callback = None`: Callable invoked as `epoch_callback(epoch, autoencoder)` after every epoch. It persists nothing itself - the caller decides what, if anything, to snapshot.


## Functions

After initializing the Embedder object, the main functions for using POME are:

- `fit(X, y=None)`: Training POME on the given input dataframe, with the input format as specified above.
- `get_embeddings()`: Return computed embeddings in dataframe format. Output is a four-tuple of sample embeddings (position 0), variable embeddings (position 1), continuous-bin embeddings (position 2), and a mapping from sample name to its row in the attention matrix (position 3). Variable embeddings are the learned variable encodings e_j, bin embeddings the (fixed) bin encodings e_b; bins that no value node uses are NaN.
- `get_value_node_embeddings(level="input")`: Embeddings of all value nodes (categories and numeric bins), indexed `"variable=value"`. `level="input"` gives the normalized initial features fed into the encoder, `level="latent"` the encoder outputs (same space as the sample embeddings).
- `transform(X)`: Embed new, unseen samples with the frozen trained encoder, without retraining. `X` must contain exactly the same variables as the training data plus the type column, and every sample must share at least one observed, known value with the training data — a sample whose values are all missing or unseen carries no signal and raises. Returns a `(num_new_samples, embedding_dimension)` dataframe.
- `impute_all(na_value : float)`: Imputes all missing values specified by `na_value` in the input dataset, and directly returns the imputed dataframe. Categorical values are imputed by scoring candidate values with the trained decoder, continuous ones by a regression head on the sample encoding and the learned variable encoding e_j. Requires `enable_imputation=True`.


## License

POME is released under the GPL-3.0 license, see [LICENSE](./LICENSE).
