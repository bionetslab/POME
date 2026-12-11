import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.transforms import ToUndirected
import pandas as pd
import numpy as np
from torch_geometric.seed import seed_everything
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import joblib
from pome.models import GraphAutoencoder, ValueRegressor
from pome.utils import EarlyStopping, spectral_encoding_table, spectral_sample_embedding, gram_discrepancy, compute_roc, repeat_pad_to_max_cols, NegativeSampler, bin_column_non_linear, bin_column_with_na_adjusted, signed_power_bins, get_zscore_bins

def make_deterministic(seed=42):
    # 1. Basic seeding
    seed_everything(seed)
    
    # 2. PyTorch specific
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 3. Handle potential hashing randomness
    os.environ["PYTHONHASHSEED"] = str(seed)

class Embedder(BaseEstimator, ClassifierMixin):

    def __init__(self,
                 embedding_dimension=32,
                 lr = 0.01,
                 bins_per_continuous=15,
                 epochs=None,
                 device="cpu",
                 layer_type : str = None,
                 type_column : str = "type",
                 na_encoding : float = -99.0,
                 informative_nas : list = [],
                 file_name : str = None,
                 output_path : str = None,
                 discretization_type : str = "z",
                 enable_imputation : bool = False,
                 epoch_checkpoints : int = -1,
                 embedding_csv_epochs : int = -1,
                 epoch_callback = None,
                 regressor_epochs : int = 600,
                 regressor_lr : float = None,
                 regressor_weight_decay : float = 1e-4,
                 lr_schedule : str = "cosine",
                 negatives : str = "sampled",
                 efficient : str = "memory",
                 variable_anchor_weight : float = 0.1,
                 gram_anchor_weight : float = 10.0,
                 gram_reference_components : int = 8,
                 inductive : bool = False,
                 early_stopping : bool = True,
                 cv_folds : int = 3,
                 cv_eval_every : int = 10,
                 cv_seed : int = 42,
                 stopping_tol : float = 0.01,
                 stopping_patience : int = 3,
                 stopping_smoothing : float = 0.3,
                 ):
        self.embedding_dimension=embedding_dimension
        self.bins_per_continuous=bins_per_continuous
        # Training budget. None (default) = 2000 epochs, transductive and inductive (see below).
        if epochs is not None and not (isinstance(epochs, (int, np.integer)) and epochs >= 1):
            raise ValueError("epochs must be None or an int >= 1.")
        self.epochs = epochs
        self.device = device
        self.lr = lr
        # GNN layer of the encoder: "GAT", "GCN" or "SAGE". None (default) = "GAT" with
        # inductive=True (best embeddings for unseen samples in our ablation) and "SAGE" otherwise
        # (transductive embedding and imputation). Resolved by `_encoder_layer()`.
        self.layer_type = layer_type
        self.model = None
        self.type_column = type_column
        self.non_informative_na = na_encoding
        self.informative_nas = informative_nas
        self.file_name = file_name
        self.output_path = output_path
        self.discretization_type = discretization_type
        self.enable_imputation = enable_imputation
        self.save_epochs = epoch_checkpoints
        # When > 0, dump the current sample/variable/bin embeddings to CSV every
        # `embedding_csv_epochs` epochs during training (see `train_gnn`). Disabled by default
        # (-1); when disabled the training loop is completely unaffected.
        self.embedding_csv_epochs = embedding_csv_epochs
        # Optional lightweight per-epoch hook. When set to a callable, it is invoked after every
        # training epoch as `epoch_callback(epoch, autoencoder)` where `epoch` is the number of
        # completed epochs (1-indexed) and `autoencoder` is the live model. Unlike `epoch_checkpoints`
        # (which joblib-dumps the whole Embedder) this persists nothing itself -- the caller decides
        # what, if anything, to snapshot (e.g. clone `autoencoder.state_dict()` in memory). Disabled
        # by default (None); when disabled the training loop is completely unaffected.
        self.epoch_callback = epoch_callback
        # Numeric imputation trains a small regression head on the frozen embeddings: for a
        # missing continuous cell it predicts the value from concat(sample_encoding,
        # variable_embedding). These knobs tune that head (training budget, learning rate,
        # weight decay); regressor_lr=None falls back to the embedder's own lr.
        self.regressor_epochs = regressor_epochs
        self.regressor_lr = regressor_lr
        self.regressor_weight_decay = regressor_weight_decay
        # Learning-rate schedule of the GNN training. "cosine" (default since 1.3) / "linear":
        # decay from `lr` to 0 over the trained epochs, so the parameters settle instead of ending
        # at a random point of the optimizer's noise ball. "constant" (POME <= 1.2): Adam at `lr`
        # for all epochs.
        if lr_schedule not in ("constant", "cosine", "linear"):
            raise ValueError("lr_schedule must be 'constant', 'cosine' or 'linear'.")
        self.lr_schedule = lr_schedule
        # Negatives of the link-prediction loss. "sampled" (default): per positive
        # sample-variable pair, one random alternative value of that variable per epoch. "all":
        # score every alternative value of the pair each epoch, each weighted 1/(#alternatives),
        # which is exactly the expectation of the sampled loss -- the loss becomes deterministic.
        if negatives not in ("sampled", "all"):
            raise ValueError("negatives must be 'sampled' or 'all'.")
        self.negatives = negatives
        # Storage of the negative sampling; both give identical fits on CPU.
        # "memory" (default): a compact pool (utils.NegativeSampler) stores per pair only its
        # sample, variable and number of alternatives; the random indices are drawn epoch by
        # epoch and negative edges are built on the fly. "runtime" (default up to Dec 2026):
        # every pair's alternative values are materialized as their own tensor and the indices
        # of all epochs are drawn up front, an (epochs x #pairs) int64 tensor (16 KB per
        # observed entry at 2000 epochs). Despite its name it is the slower one: building the
        # per-pair tensors costs ~30 us per observed entry. On CPU both draw the same indices;
        # on CUDA the draws differ from the second epoch on (same distribution), so "runtime"
        # is needed only to reproduce earlier GPU fits exactly.
        if efficient not in ("runtime", "memory"):
            raise ValueError("efficient must be 'runtime' or 'memory'.")
        self.efficient = efficient
        # Encoding table. Each node's input feature is normalize(e_a + e_b) over table rows (samples:
        # their own row; value nodes: variable row e_j + value row e_v, with e_v a category, numeric
        # bin or NA code). The table is initialized from the spectral embedding (degree-normalized
        # SVD) of the bipartite sample-value graph; the shared variable / value rows are fitted to
        # it by least squares (see utils.spectral_encoding_table). Deterministic given the data.
        # Sample and value rows stay fixed at this initialization. The variable encodings e_j are
        # learned, with the penalty variable_anchor_weight * mean_j ||e_j - e_j_init||^2 keeping
        # them near their spectral initialization (default 0.1; 0 = no anchor, inf = frozen e_j).
        # Because the value rows are fixed, the learned e_j are identifiable and can be compared
        # directly via cosine similarity.
        if not variable_anchor_weight >= 0:
            raise ValueError("variable_anchor_weight must be >= 0 (or float('inf')).")
        self.variable_anchor_weight = float(variable_anchor_weight)
        # Output Gram anchor: adds gram_anchor_weight * mean_ij (z_i.z_j - x_i.x_j)^2 over the
        # training samples, where z_i are the (unit-length) GAT outputs and x_i the unit-length
        # spectral sample coordinates (utils.spectral_sample_embedding). It pins the sample-sample
        # cosine geometry of the output -- the quantity downstream clustering / kNN / probes see --
        # to a deterministic reference, while leaving rotations of the output free. Default 10,
        # 0 disables it.
        if not (gram_anchor_weight >= 0 and np.isfinite(gram_anchor_weight)):
            raise ValueError("gram_anchor_weight must be a finite number >= 0.")
        self.gram_anchor_weight = float(gram_anchor_weight)
        # Number k of leading non-trivial spectral components forming the Gram reference x_i
        # (default 8; None = all embedding_dimension components). A small k keeps only the dominant,
        # cluster-level structure of the spectral embedding; with all d components the reference
        # spreads the sample variance over many weak directions and dilutes cluster separation.
        if gram_reference_components is not None and not (
                isinstance(gram_reference_components, (int, np.integer))
                and gram_reference_components >= 1):
            raise ValueError("gram_reference_components must be None or an int >= 1.")
        self.gram_reference_components = (None if gram_reference_components is None
                                          else int(gram_reference_components))
        # Inductive use (embedding unseen samples with transform()): with `early_stopping` (default)
        # fit() first selects the number of training epochs by a sample-holdout CV: `cv_folds` folds hold out whole samples and are
        # trained in lockstep (constant lr); every `cv_eval_every` epochs the held-out samples are
        # embedded inductively (exactly like transform()) and their link-prediction ROC-AUC (their
        # observed values vs. all alternative values of the same variable) is averaged over the
        # folds. Classical early stopping on this AUC, smoothed by a causal exponential moving
        # average (weight `stopping_smoothing` on the newest check), stops after
        # `stopping_patience` checks without an (absolute) improvement of more than `stopping_tol`,
        # and the epoch of the best smoothed AUC is selected. The final model is then trained on all
        # samples for that many epochs (lr schedule over the selected epochs). The rule and its
        # defaults were chosen by the downstream linear-probing regret of unseen samples (3 datasets,
        # embedding sizes 16/32/64, 10 splits) among label-free criteria. transform() works after
        # any fit.
        self.inductive = inductive
        if not (isinstance(cv_folds, (int, np.integer)) and cv_folds >= 2):
            raise ValueError("cv_folds must be an int >= 2.")
        if not (isinstance(cv_eval_every, (int, np.integer)) and cv_eval_every >= 1):
            raise ValueError("cv_eval_every must be an int >= 1.")
        EarlyStopping(stopping_tol, stopping_patience, stopping_smoothing)  # validates the values
        self.early_stopping = early_stopping
        self.cv_folds = cv_folds
        self.cv_eval_every = cv_eval_every
        self.cv_seed = cv_seed
        self.stopping_tol = stopping_tol
        self.stopping_patience = stopping_patience
        self.stopping_smoothing = stopping_smoothing

    @property
    def num_epochs(self):
        """Number of training epochs of the final fit.

        Before fit(): the budget, i.e. `epochs` or its default (2000). After an
        inductive fit with early stopping: the CV-selected number of epochs that was trained.
        """
        if getattr(self, "_selected_epochs", None) is not None:
            return self._selected_epochs
        return self.max_epochs

    @property
    def max_epochs(self):
        """Training budget: `epochs`, or its default (2000)."""
        if self.epochs is not None:
            return int(self.epochs)
        return 2000

    def _encoder_layer(self) -> str:
        """GNN layer type used for the encoder (resolves `layer_type=None`)."""
        if self.layer_type is not None:
            layer = str(self.layer_type).upper()
            if layer not in ("GAT", "GCN", "SAGE"):
                raise ValueError(f"Unknown layer_type: {self.layer_type}. Choose from ['GAT', 'GCN', 'SAGE'] or None.")
            return layer
        return "GAT" if self.inductive else "SAGE"

    def fit(self, X, y=None):
        """Sklearn-based fit method for given tabular df.

        Args:
            X (tuple): Tuple storing the following data:
                - df (pd.DataFrame): Tabular df storing data matrix.
                - type_column (str): Name of column in df that stores variable type.
                - non_informative_na (float): Encoding value of non-informative NA.
                - informative_nas (list): List of encoding values of NAs that carry relevant information.
        """
        # Translate input data into graph based format.
        input_data = X.copy()

        # For inductive use, first select the number of training epochs by sample-holdout CV with
        # early stopping on the held-out link AUC. The global torch RNG is saved/restored around
        # the CV, so the final training is bit-identical to a fit with that fixed epoch count.
        self._selected_epochs = None
        if self.inductive and self.early_stopping:
            rng_state = torch.get_rng_state()
            try:
                selected = self._select_epochs_via_cv(input_data)
            finally:
                torch.set_rng_state(rng_state)
            self._selected_epochs = selected

        discrete_data, graph_data, _, sample_node_dict, value_node_dict, var_value_dict, neg_edges_per_pair, variable_names, variable_embedding_ids, cont_bin_names, cont_bin_embedding_ids, bin_stats = self.data_to_graph(
                          input_data,
                          dtype_col=self.type_column,
                          ignore_na=self.non_informative_na,
                          keep_na=self.informative_nas
                          )

        # Save data structures potentially needed for imputation later on.
        self._neg_edges_per_pair = neg_edges_per_pair
        self._sample_node_dict = sample_node_dict
        self._variable_names = variable_names
        self._cont_bin_names = cont_bin_names
        self._X = input_data
        self._value_node_dict = value_node_dict
        self._bin_stats = bin_stats

        if self.enable_imputation:
            self._discretized_data = discrete_data
            self._var_value_dict = var_value_dict
            self._cat_vars = set(self._X.index[self._X[self.type_column].isin(['nominal', 'cat', 'ordinal'])])

        # Store actual dataframe without type column for potential imputation later.
        self._cont_vars = set(self._X.index[self._X[self.type_column].isin(['numerical', 'cont'])])
        self._X.drop(columns=[self.type_column], inplace=True)

        # Compute node-based embeddings.
        node_embeddings, variable_embeddings, bin_embeddings, auc, ap = self.compute_node_embeddings(graph_data,
                                                                                     variable_embedding_ids,
                                                                                     cont_bin_embedding_ids)
        self._graph_data = graph_data  # graph_data is on CPU after compute_node_embeddings
        self._auc = auc
        self._ap = ap
        self._all_embeddings = node_embeddings
        self._variable_embeddings = variable_embeddings
        self._bin_embeddings = bin_embeddings

        if self.enable_imputation and self._cont_vars:
            self._fit_value_regressor()

        return self
    
    def return_ap_score(self):
        return self._ap
    
    def decision_function(self, X):
        """Not used in this setup."""
        return np.array([])  # placeholder
    

    # ------------------------------------------------------------------ embedding getters
    #
    # All embeddings are defined up to one global rotation (absorbed by the first GAT layer):
    # cosines and distances are well defined, raw coordinates of different runs must be aligned
    # (e.g. Procrustes) before being compared.

    def _check_fitted(self):
        if not hasattr(self, '_all_embeddings'):
            raise ValueError("Run fit() first before extracting sample embeddings!")

    @torch.no_grad()
    def _value_node_inputs(self, model=None):
        """Normalized initial value-node features h0 for every graph node (CPU tensor)."""
        model = self.model if model is None else model
        W = model.node_embeddings.weight.detach().cpu()
        n2e = model.node_to_embeddings.cpu()
        h0 = W[n2e[:, 0]] + W[n2e[:, 1]]
        return h0 / h0.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)

    def _used_bin_mask(self, model=None):
        """Bool mask over the continuous-bin rows: True for bins used by a numeric value node.

        Bins that no value node uses keep their (random) placeholder row and are reported as NaN.
        """
        model = self.model if model is None else model
        n2e = model.node_to_embeddings.cpu()
        bin_rows = model.bin_embedding_ids.cpu().long()
        value_rows = n2e[len(self._sample_node_dict):]
        return torch.isin(bin_rows, value_rows[:, 1])

    def _bin_matrix(self, bins, model=None):
        bins = torch.as_tensor(bins).detach().cpu().clone()
        bins[~self._used_bin_mask(model)] = float('nan')
        return bins.numpy()

    def get_value_node_embeddings(self, level="input"):
        """Embeddings of all value nodes (categories and numeric bins), indexed "variable=value".

        Args:
            level (str): "input" for the normalized initial features normalize(e_j + e_c) fed into
                the GAT encoder, "latent" for the encoder outputs z (same space as the sample
                embeddings).
        """
        self._check_fitted()
        if level == "input":
            matrix = self._value_node_inputs()
        elif level == "latent":
            matrix = self._all_embeddings.detach().cpu()
        else:
            raise ValueError(f"Unknown level '{level}'. Choose from ['input', 'latent'].")
        labels = list(self._value_node_dict.keys())
        rows = [self._value_node_dict[label] for label in labels]
        cols = [f'dim_{i}' for i in range(self.embedding_dimension)]
        return pd.DataFrame(matrix[rows].numpy(), index=labels, columns=cols)

    def get_embeddings(self):
        """Extract the computed embeddings.

        Returns:
            (sample_df, variable_df, bin_df, sample_to_attention_index). sample_df holds the GAT
            outputs of the samples, variable_df the learned variable encodings e_j and bin_df
            the (fixed) continuous-bin encodings e_b (NaN for bins no value node uses). All are
            defined up to a global rotation; use cosine/Euclidean geometry, or align runs (e.g.
            Procrustes) before comparing raw coordinates across runs.
        """
        self._check_fitted()
        variable_matrix = self._variable_embeddings
        bin_matrix = self._bin_matrix(self._bin_embeddings)
        sample_rows = list(self._sample_node_dict.values())
        sample_to_attention_index = {sample: row for row, sample in enumerate(self._sample_node_dict.keys())}
        embedding_cols = [f'dim_{i}' for i in range(self.embedding_dimension)]
        embedding_df = pd.DataFrame(self._all_embeddings[sample_rows].numpy(),
                                    index=list(self._X.columns), columns=embedding_cols)
        variable_df = pd.DataFrame(variable_matrix, index=self._variable_names, columns=embedding_cols)
        bin_df = pd.DataFrame(bin_matrix, index=self._cont_bin_names, columns=embedding_cols)
        return embedding_df, variable_df, bin_df, sample_to_attention_index

    def impute_all(self, na_value : float):
        """Impute missing values for all samples in dataframe based on fitted node embeddings.

        Args:
            na_value (float): Impute all data entries that possess this missing value encoder.
        """
        
        if self.enable_imputation == False:
            raise ValueError("Embedder object has not been initialized with enable_imputation=True. Please re-train.")
        
        samples = list(self._discretized_data.columns)
        # One imputed column per sample; no copy of the whole table per sample (was quadratic in
        # the number of samples) and no column-by-column insertion into a growing frame.
        columns = {sample: self._impute_column(sample, na_value) for sample in samples}
        return pd.DataFrame(columns, index=self._X.index)
    
    def impute_sample(self, sample_colum : str, na_value : float):
        """Impute missing values for given sample in dataframe based on fitted node embeddings.

        Args:
            sample_colum (str): Sample name whose values are supposed to be imputed.
            na_value (float): Impute all data entries that possess this missing value encoder.
        """
        if not self.enable_imputation:
            raise ValueError("Embedder object was created without imputation setup. Please reinstantiate Embedder object with enable_imputation=True.")

        imputed_df = self._X.copy()
        imputed_df[sample_colum] = self._impute_column(sample_colum, na_value)
        return imputed_df

    def _impute_column(self, sample_colum, na_value):
        """The given sample's column of the data with its missing values imputed (a copy)."""
        imputed_col = self._X[sample_colum].copy()
        # Extract all positions (i.e. variables) in given sample that possess this missing value.
        impute_variables = self._discretized_data.index[self._discretized_data[sample_colum] == na_value].tolist()
        
        for variable in impute_variables:
            # Continuous variables: predict the value with the regression head trained on the
            # frozen embeddings. A continuous variable with no training observations has no head
            # entry -> fall back to its observed mean (NaN if it was never observed at all).
            if variable in self._cont_vars:
                if (hasattr(self, "_value_regressor")
                        and variable in self._reg_target_stats):
                    imputed_col.loc[variable] = self._regress_value(
                        variable, sample_colum)
                else:
                    imputed_col.loc[variable] = self._observed_mean(variable)
                continue

            # Categorical variables: pick the category whose value node the decoder scores most
            # similar to the sample node.
            potential_categories = [value for value, is_not_na in self._var_value_dict[variable] if is_not_na]
            category_indices = torch.tensor(
                [self._value_node_dict[value] for value in potential_categories],
                dtype=torch.long,
                device=self._all_embeddings.device
            )
            sample_index = torch.tensor(
                [self._sample_node_dict[sample_colum]] * len(potential_categories),
                dtype=torch.long,
                device=self._all_embeddings.device
            )

            # Edge index shape: [2, num_potential_categories]
            edge_index = torch.stack([sample_index, category_indices])

            # Get similarity scores from decoder
            with torch.no_grad():
                similarities = self._fitted_decoder(self._all_embeddings, edge_index)

            # Find category with highest similarity and extract its value.
            best_idx = torch.argmax(similarities).item()
            closest_value = potential_categories[best_idx]
            imputed_col.loc[variable] = float(closest_value.split("=")[1])

        return imputed_col

    def _observed_mean(self, variable):
        """Observed (non-missing) mean of a continuous variable; NaN if never observed.

        Fallback for continuous variables that carry no training signal for the regression
        head (e.g. a variable missing in every training sample)."""
        obs = self._X.loc[variable].astype(float)[
            self._observed_continuous_mask(self._X.loc[variable])]
        return float(obs.mean()) if len(obs) else np.nan


    def _remap_to_populated_bin(self, var, bin_id):
        """Return the nearest bin index to bin_id that has a node in the training graph."""
        for delta in range(1, self.bins_per_continuous):
            for candidate in (bin_id - delta, bin_id + delta):
                if 0 <= candidate < self.bins_per_continuous:
                    if f"{var}={float(candidate)}" in self._value_node_dict:
                        return candidate
        return None

    def _get_bin_id(self, variable, value):
        """Map a single continuous value to its training-time bin ID."""
        stats = self._bin_stats[variable]
        if stats['type'] == 'z':
            std = stats['std']
            z = 0.0 if std == 0 else (value - stats['mean']) / std
            result = pd.cut([z], bins=get_zscore_bins(self.bins_per_continuous), labels=False)
            bin_val = result[0]
            return None if pd.isna(bin_val) else int(bin_val)
        elif stats['type'] == 'nonlinear':
            return int(np.digitize(value, stats['edges'][1:-1], right=True))
        return None

    def _sample_value_node_pairs(self, input_data, sample):
        """Map one new sample to the training value nodes it connects to.

        Reproduces the edge-construction logic used during fit(): continuous values
        are mapped to their training-time bin (with empty-bin remapping), NA sentinels
        are skipped, and unseen categories are dropped.

        Returns:
            list[tuple[str, int]]: (variable, value_node_index) pairs for each observed,
                                   in-vocabulary value of the sample.
        """
        pairs = []
        # One column read instead of a .loc lookup per cell (same scalars, see data_to_graph).
        for var, raw in zip(input_data.index, input_data[sample]._values):
            if pd.isna(raw):
                raise ValueError("Actual NA entry detected in input dataframe.")
            value = float(raw)
            if value == self.non_informative_na:
                continue

            if var in self._cont_vars and value not in self.informative_nas:
                bin_id = self._get_bin_id(var, value)
                if bin_id is None:
                    continue
                value_label = f"{var}={float(bin_id)}"
                if value_label not in self._value_node_dict:
                    remapped = self._remap_to_populated_bin(var, bin_id)
                    if remapped is None:
                        continue
                    value_label = f"{var}={float(remapped)}"
            else:
                value_label = f"{var}={value}"
                if value_label not in self._value_node_dict:
                    continue

            pairs.append((var, self._value_node_dict[value_label]))
        return pairs

    def _augmented_edge_index(self, pairs_per_sample, base_idx, device):
        """Build the augmented edge_index that injects new sample nodes into the training graph.

        Only ``value_node -> new_node`` edges are added: each new sample *receives* messages
        from the frozen value nodes but never sends any back. This keeps the shared value-node
        representations identical to training and lets every new sample be encoded in a single
        pass without perturbing the training nodes or interfering with each other.

        Args:
            pairs_per_sample (list[list[tuple[str, int]]]): per-new-sample (var, value_node) pairs.
            base_idx (int): node index assigned to the first new sample (subsequent samples
                            are base_idx+1, base_idx+2, ...).
            device: torch device.

        Returns:
            torch.Tensor | None: augmented edge_index, or None if no new edges could be built.
        """
        value_src, new_dst = [], []
        for offset, pairs in enumerate(pairs_per_sample):
            node = base_idx + offset
            for _, value_node in pairs:
                # PyG convention: a message flows src -> dst, so value_node -> new_node lets
                # the new sample aggregate from its value nodes (and never the reverse).
                value_src.append(value_node)
                new_dst.append(node)
        if not value_src:
            return None
        recv_edges = torch.tensor([value_src, new_dst], dtype=torch.long, device=device)
        training_edge_index = self._graph_data.edge_index.to(device)
        return torch.cat([training_edge_index, recv_edges], dim=1)

    def _frozen_encode(self, augmented_embeds, augmented_edge_index):
        """Normalize node inputs, run the frozen encoder, and L2-normalize the latents.

        Mirrors GraphAutoencoder.get_embeddings exactly so training (transductive) and
        inductive nodes are processed identically.
        """
        norms = augmented_embeds.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
        augmented_embeds = augmented_embeds / norms
        latent = self.model.encoder(augmented_embeds, augmented_edge_index)
        norms = latent.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
        return latent / norms

    def transform(self, X):
        """Generate embeddings for new, unseen samples using the frozen trained encoder.

        The trained model weights are never updated (no retraining). Each new sample is added
        to the training graph as a node connected to the training value nodes it observes, with
        edges pointing *only* from value nodes to the new sample. Because the new samples never
        send messages back, the shared value-node representations stay identical to training
        and all new samples are encoded in a single forward pass without affecting the training
        nodes or one another. The new node's own ("self-loop") input embedding is set to zeros:
        the trained encoder assigns negligible weight to a sample node's self-loop, so the
        embedding is determined by which value nodes the sample connects to (its data), and a
        data-derived initialization was found to have no measurable effect.

        Empirically this places inductive embeddings in the same distribution as the
        transductive training embeddings (Rosenbaum cross-match z ~ 0). Adding the new samples
        with bidirectional edges instead perturbs the value nodes and is markedly
        out-of-distribution.

        Every sample must share at least one observed, in-vocabulary value with the training
        data; an edgeless sample (all values missing / unseen) has no signal and raises.

        Args:
            X (pd.DataFrame): New samples in the same format as the training data
                              (rows=variables, columns=new_samples+type_column).

        Returns:
            pd.DataFrame: Embedding matrix with shape (num_new_samples, embedding_dimension),
                          indexed by sample name.
        """
        if not hasattr(self, '_graph_data'):
            raise ValueError("Run fit() first before calling transform()!")

        input_data = X.copy()
        new_samples = [c for c in input_data.columns if c != self.type_column]
        input_data.drop(columns=[self.type_column], inplace=True)

        new_vars = set(input_data.index)
        train_vars = set(self._variable_names)
        if new_vars != train_vars:
            missing = sorted(train_vars - new_vars)
            extra = sorted(new_vars - train_vars)
            parts = []
            if missing:
                parts.append(f"missing from input: {missing}")
            if extra:
                parts.append(f"not seen during training: {extra}")
            raise ValueError("Variable mismatch between transform input and training data — " + "; ".join(parts))

        # Resolve which training value nodes each new sample connects to. Every sample must
        # have at least one valid edge, otherwise it carries no signal for the encoder.
        pairs_per_sample = [self._sample_value_node_pairs(input_data, s) for s in new_samples]
        edgeless = [s for s, pairs in zip(new_samples, pairs_per_sample) if not pairs]
        if edgeless:
            raise ValueError(
                f"No valid edges for sample(s) {edgeless}: none of their values are observed, "
                "in-vocabulary values shared with the training data, so they have no signal. "
                "Every sample must share at least one value with the training data.")

        self.model.eval()
        with torch.no_grad():
            latent, num_existing_nodes = self._inductive_forward(pairs_per_sample)
            new_latent = latent[num_existing_nodes:].cpu()

        embedding_cols = [f'dim_{i}' for i in range(self.embedding_dimension)]
        return pd.DataFrame(new_latent.numpy(), index=new_samples, columns=embedding_cols)

    def _observed_continuous_mask(self, series):
        """Boolean mask over a variable's row selecting observed (non-missing) continuous cells."""
        col = series.astype(float)
        return ~((col == self.non_informative_na) | col.isin(self.informative_nas) | col.isna())

    def _reg_target_standardization(self, var):
        """(mean, std) used to standardize a continuous variable's regression targets.

        Reuses the z-score bin stats when available; otherwise (nonlinear mode) computes them
        from the observed values. std is guarded to 1.0 for constant / degenerate variables.
        """
        stats = self._bin_stats[var]
        if stats['type'] == 'z':
            mean, std = float(stats['mean']), float(stats['std'])
        else:
            obs = self._X.loc[var].astype(float)[self._observed_continuous_mask(self._X.loc[var])]
            mean = float(obs.mean()) if len(obs) else 0.0
            std = float(obs.std(ddof=0)) if len(obs) else 1.0
        if std == 0 or not np.isfinite(std):
            std = 1.0
        return mean, std

    def _fit_value_regressor(self):
        """Train the regression head on the frozen embeddings for numeric imputation.

        The head maps ``concat(sample_feature, variable_feature) -> standardized value``. The
        sample feature is the sample node's encoding (the model's own input, taken before the GAT
        encoder), the variable feature the learned variable encoding e_j. Sample features
        are variable-independent, so a single cached matrix (``_sample_encodings``) serves both
        training and inference and the features are identically distributed at both times.
        Training is full-batch with an L1 loss and is deterministic under the global seed.
        """
        device = next(self.model.parameters()).device
        self.model.eval()

        # Populated only for variables that actually yield training pairs; a continuous
        # variable never observed in training stays out and falls back to its observed mean.
        self._reg_target_stats = {}

        sample_names = list(self._sample_node_dict.keys())
        self._reg_sample_order = {s: i for i, s in enumerate(sample_names)}
        sample_node_idx = torch.tensor(
            [self._sample_node_dict[s] for s in sample_names],
            dtype=torch.long, device=device)

        with torch.no_grad():
            c1 = self.model.node_embeddings(self.model.node_to_embeddings[:, 0].to(device))
            c2 = self.model.node_embeddings(self.model.node_to_embeddings[:, 1].to(device))
            training_embeds = c1 + c2
            self._reg_variable_features = {
                v: torch.as_tensor(self._variable_embeddings[k]).detach().cpu()
                for k, v in enumerate(self._variable_names) if v in self._cont_vars}

            # Pre-encoder sample features are variable-independent; cache once for inference.
            self._sample_encodings = training_embeds[sample_node_idx].detach().to('cpu')

            sample_feats, var_feats, targets = [], [], []
            for var in sorted(self._cont_vars):
                # A variable with no value nodes carries no learnable signal.
                if not self._var_value_dict[var]:
                    continue

                row = self._X.loc[var]
                obs_samples = [s for s in row.index[self._observed_continuous_mask(row)]
                               if s in self._sample_node_dict]
                if not obs_samples:
                    continue

                mean, std = self._reg_target_standardization(var)
                self._reg_target_stats[var] = (mean, std)
                s_idx = [self._sample_node_dict[s] for s in obs_samples]
                var_emb = self._reg_variable_features[var].to(device)

                s_idx_t = torch.tensor(s_idx, dtype=torch.long, device=device)
                feats = training_embeds[s_idx_t]
                tgt = torch.tensor(
                    [(float(row[s]) - mean) / std for s in obs_samples],
                    dtype=feats.dtype, device=device)
                sample_feats.append(feats)
                var_feats.append(var_emb.unsqueeze(0).expand(len(s_idx), -1))
                targets.append(tgt)

        if not sample_feats:
            return  # no observed continuous values to learn from

        sample_feats = torch.cat(sample_feats, dim=0)
        var_feats = torch.cat(var_feats, dim=0)
        targets = torch.cat(targets, dim=0)

        reg = ValueRegressor(self.embedding_dimension).to(device)
        lr = self.regressor_lr if self.regressor_lr is not None else self.lr
        optimizer = torch.optim.Adam(reg.parameters(), lr=lr,
                                     weight_decay=self.regressor_weight_decay)

        # L1 (not MSE): the imputation metric is MAE, whose minimizer is the conditional
        # median -- targeted directly and robust to the heavy-tailed values in these datasets.
        reg.train()
        for _ in range(self.regressor_epochs):
            optimizer.zero_grad()
            F.l1_loss(reg(sample_feats, var_feats), targets).backward()
            optimizer.step()
        reg.eval()
        self._value_regressor = reg.to('cpu')

    def _regress_value(self, variable, sample):
        """Predict a continuous value for (variable, sample) from the frozen embeddings.

        Uses the cached pre-encoder sample feature and the variable's feature, then
        de-standardizes the head's output with the variable's stored (mean, std).
        """
        sample_emb = self._sample_encodings[self._reg_sample_order[sample]].unsqueeze(0)
        var_emb = self._reg_variable_features[variable].unsqueeze(0)
        with torch.no_grad():
            std_pred = self._value_regressor(sample_emb, var_emb).item()
        mean, std = self._reg_target_stats[variable]
        return std_pred * std + mean
    def _inductive_forward(self, pairs_per_sample):
        """Inject new sample nodes into the frozen training graph and encode all nodes in one pass.

        Builds the augmented input feature matrix (frozen training-node embeddings, i.e.
        component_1 + component_2, followed by a zero self-loop feature per new sample), appends the
        directed value_node -> new_sample edges, and runs the frozen encoder. Used by transform(),
        which slices off the new-sample rows.

        Returns:
            (latent, num_existing_nodes): latent embeddings for every node in the augmented graph
            (training nodes 0..num_existing_nodes-1, then the new sample nodes), and the count of
            pre-existing training nodes.
        """
        num_existing_nodes = self._graph_data.num_nodes
        device = next(self.model.parameters()).device

        # Frozen training-node input embeddings (component_1 + component_2). New sample nodes get a
        # zero self-loop feature (the encoder ignores it; the embedding comes entirely from the value
        # nodes the sample connects to).
        c1 = self.model.node_embeddings(self.model.node_to_embeddings[:, 0].to(device))
        c2 = self.model.node_embeddings(self.model.node_to_embeddings[:, 1].to(device))
        training_embeds = c1 + c2

        new_sample_embeds = torch.zeros(
            len(pairs_per_sample), self.embedding_dimension,
            device=device, dtype=training_embeds.dtype)
        augmented_embeds = torch.cat([training_embeds, new_sample_embeds], dim=0)
        augmented_edge_index = self._augmented_edge_index(
            pairs_per_sample, num_existing_nodes, device)
        latent = self._frozen_encode(augmented_embeds, augmented_edge_index)
        return latent, num_existing_nodes

    def _select_epochs_via_cv(self, input_data):
        """Select the number of training epochs by sample-holdout CV with early stopping.

        The `cv_folds` folds are trained in lockstep for at most `max_epochs` epochs; every
        `cv_eval_every` epochs the fold-mean held-out link AUC is fed to an ``EarlyStopping`` rule
        (see __init__). The trace of checks is kept in ``self._cv_trace`` (columns epoch, val_auc,
        val_auc_smoothed).

        Returns:
            int: the selected number of epochs (at least `cv_eval_every`; the full budget when the
                 CV is infeasible).
        """
        budget = self.max_epochs
        self._cv_trace = None
        sample_cols = [c for c in input_data.columns if c != self.type_column]
        if len(sample_cols) < self.cv_folds:
            print(f"[inductive] Not enough samples ({len(sample_cols)}) for {self.cv_folds}-fold CV; "
                  f"training the full budget of {budget} epochs.")
            return budget

        kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.cv_seed)
        contexts = []
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(sample_cols)):
            train_df = input_data[[sample_cols[i] for i in train_idx] + [self.type_column]]
            val_df = input_data[[sample_cols[i] for i in val_idx] + [self.type_column]]
            ctx = self._build_cv_fold(train_df, val_df, fold_idx, budget)
            if ctx is not None:
                contexts.append(ctx)
        if len(contexts) < 2:
            print(f"[inductive] Only {len(contexts)} usable CV fold(s); "
                  f"training the full budget of {budget} epochs.")
            return budget

        rule = EarlyStopping(self.stopping_tol, self.stopping_patience, self.stopping_smoothing)
        rows = []
        for e in range(budget):
            for ctx in contexts:
                self._train_epoch(ctx["model"], ctx["optimizer"], ctx["graph_data"],
                                  ctx["train_tensors"], e)
            if (e + 1) % self.cv_eval_every:
                continue
            aucs = [self._cv_val_auc(ctx) for ctx in contexts]
            aucs = [v for v in aucs if np.isfinite(v)]
            if not aucs:
                continue
            stopped = rule.update(e + 1, float(np.mean(aucs)))
            rows.append(dict(epoch=e + 1, val_auc=float(np.mean(aucs)),
                             val_auc_smoothed=rule.smoothed))
            if stopped:
                break
        self._cv_trace = pd.DataFrame(rows)
        selected = max(int(rule.selected_epoch(budget)), self.cv_eval_every)
        print(f"[inductive] early stopping {'fired' if rule.stopped else 'did not fire'} "
              f"at epoch {rows[-1]['epoch'] if rows else 0}; selecting epochs={selected}.")
        return selected

    def _build_cv_fold(self, train_df, val_df, fold_idx, budget):
        """Set up one CV fold: train-graph, model, training tensors, and held-out validation links.

        Uses a throwaway Embedder so the inductive helpers (bin mapping, value-node lookup, directed
        injection, frozen encoding) can be reused without mutating ``self``.

        Returns:
            dict | None: fold context, or None if the fold has no trainable negatives.
        """
        fold = Embedder(
            embedding_dimension=self.embedding_dimension,
            lr=self.lr,
            bins_per_continuous=self.bins_per_continuous,
            epochs=budget,
            device=self.device,
            layer_type=self._encoder_layer(),
            type_column=self.type_column,
            na_encoding=self.non_informative_na,
            informative_nas=self.informative_nas,
            discretization_type=self.discretization_type,
            negatives=self.negatives,
            efficient=self.efficient,
            variable_anchor_weight=self.variable_anchor_weight,
            gram_anchor_weight=self.gram_anchor_weight,
            gram_reference_components=self.gram_reference_components,
            inductive=False,
        )

        (_discrete, graph_data, _num_vars, _sample_node_dict, value_node_dict, var_value_dict,
         neg_edges_per_pair, variable_names, variable_embedding_ids, _cont_bin_names,
         cont_bin_embedding_ids, bin_stats) = fold.data_to_graph(
            train_df, dtype_col=self.type_column,
            ignore_na=self.non_informative_na, keep_na=self.informative_nas)

        if not self._has_negatives(neg_edges_per_pair):
            return None

        # Populate the attributes the inductive helpers read.
        fold._value_node_dict = value_node_dict
        fold._bin_stats = bin_stats
        fold._cont_vars = set(train_df.index[train_df[self.type_column].isin(['numerical', 'cont'])])
        fold._variable_names = variable_names

        # Build the fold model (mirrors compute_node_embeddings).
        num_embeddings = int(torch.max(graph_data.node_to_embeddings)) + 1
        graph_data = graph_data.to(self.device)
        variable_embedding_ids = variable_embedding_ids.to(self.device)
        cont_bin_embedding_ids = cont_bin_embedding_ids.to(self.device)
        fold.model = GraphAutoencoder(
            num_embeddings=num_embeddings,
            embedding_dim=self.embedding_dimension,
            encoder_layer=self._encoder_layer(),
            node_to_embeddings_index=graph_data.node_to_embeddings,
            variable_embeddings_ids=variable_embedding_ids,
            bin_embedding_ids=cont_bin_embedding_ids).to(self.device)
        self._initialize_encodings(fold.model, graph_data)
        fold._graph_data = graph_data
        optimizer = torch.optim.Adam(fold.model.parameters(), lr=self.lr)

        # Pre-sample negatives from a fold-local RNG so CV does not disturb the global RNG stream.
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.cv_seed + fold_idx)
        train_tensors = self._prepare_training_tensors(
            neg_edges_per_pair, graph_data, budget, generator=generator)

        # Held-out validation links against the fold's value vocabulary. Offsets must match
        # _augmented_edge_index / _inductive_forward, so keep the full pairs list (including
        # edgeless held-out samples, which simply contribute no links).
        val_samples = [c for c in val_df.columns if c != self.type_column]
        val_data = val_df.drop(columns=[self.type_column])
        pairs_per_sample = [fold._sample_value_node_pairs(val_data, s) for s in val_samples]

        num_existing_nodes = graph_data.num_nodes
        pos_src, pos_dst, neg_src, neg_dst = [], [], [], []
        for offset, pairs in enumerate(pairs_per_sample):
            val_node = num_existing_nodes + offset
            for var, value_node in pairs:
                pos_src.append(val_node)
                pos_dst.append(value_node)
                # Negatives: the other observed, non-NA values this variable can take (sorted, so
                # the order does not depend on the per-process string hash seed).
                cands = sorted(value_node_dict[label] for label, is_not_na in var_value_dict[var]
                               if is_not_na and value_node_dict[label] != value_node)
                for cand in cands:
                    neg_src.append(val_node)
                    neg_dst.append(cand)

        return {
            "fold": fold,
            "model": fold.model,
            "optimizer": optimizer,
            "graph_data": graph_data,
            "train_tensors": train_tensors,
            "pairs_per_sample": pairs_per_sample,
            "pos_edge_index": torch.tensor([pos_src, pos_dst], dtype=torch.long, device=self.device),
            "neg_edge_index": torch.tensor([neg_src, neg_dst], dtype=torch.long, device=self.device),
        }

    def _cv_val_auc(self, ctx):
        """Held-out link AUC of one CV fold at the current model state.

        The fold's held-out samples are embedded inductively (exactly like transform()); the AUC is
        the ROC-AUC of the decoder's link probabilities of their observed values (positives) vs. all
        alternative values of the same variable (negatives). NaN if the fold has no held-out links.
        """
        pos, neg = ctx["pos_edge_index"], ctx["neg_edge_index"]
        if not ctx["pairs_per_sample"] or pos.numel() == 0 or neg.numel() == 0:
            return float("nan")
        fold = ctx["fold"]
        fold.model.eval()
        with torch.no_grad():
            latent, _ = fold._inductive_forward(ctx["pairs_per_sample"])
            p_pos = fold.model.decoder(latent, pos).reshape(-1).clamp(1e-7, 1 - 1e-7)
            p_neg = fold.model.decoder(latent, neg).reshape(-1).clamp(1e-7, 1 - 1e-7)
        fold.model.train()
        scores = torch.cat([p_pos, p_neg]).cpu().numpy()
        labels = np.r_[np.ones(p_pos.numel()), np.zeros(p_neg.numel())]
        return float(roc_auc_score(labels, scores))

    @staticmethod
    def _has_negatives(negatives):
        """Whether a negative pool (pair dict or NegativeSampler) holds any negative edge."""
        if isinstance(negatives, NegativeSampler):
            return negatives.num_pairs > 0
        return any(v.numel() > 0 for v in negatives.values())

    def _negative_edge_chunks(self):
        """All negative edges of the fit for compute_roc: the per-pair tensors ("runtime") or the
        NegativeSampler itself ("memory"; scored chunk by chunk)."""
        negatives = self._neg_edges_per_pair
        if isinstance(negatives, NegativeSampler):
            return negatives
        return [val for _, val in negatives.items()]

    def _move_self_tensors(self, device):
        """Move all tensor-like attributes of self to given device."""
        for name, value in self.__dict__.items():
            if hasattr(value, "to") and callable(value.to):
                self.__dict__[name] = value.to(device)

    def _prepare_training_tensors(self, neg_edges_per_pair, graph_data, num_epochs, generator=None):
        """Build the negative-edge pool, pre-sampled negative indices, and BCE labels for training.

        Used by train_gnn. Moves graph tensors onto self.device in place. When `generator` is given,
        negative index sampling draws from it instead of the global RNG.

        With ``negatives="sampled"`` one negative per positive pair is drawn per epoch (indices
        pre-sampled for all epochs). With ``negatives="all"`` every alternative value of each pair is
        scored every epoch, weighted 1/(#alternatives of the pair), and the loss is normalized by
        (#positives + #pairs) -- exactly the expectation of the sampled loss, but deterministic.

        Returns:
            dict of training tensors consumed by ``_train_epoch``.
        """
        graph_data.edge_index = graph_data.edge_index.to(self.device)
        graph_data.unique_edges = graph_data.unique_edges.to(self.device)
        num_pos = graph_data.unique_edges.size(1)
        if isinstance(neg_edges_per_pair, NegativeSampler):
            return self._prepare_memory_tensors(neg_edges_per_pair, graph_data.unique_edges, generator)
        neg_edges_list = [val for _, val in neg_edges_per_pair.items() if val.numel() > 0]
        B = len(neg_edges_list)

        if self.negatives == "all":
            neg_edge_index = torch.cat(neg_edges_list, dim=1).to(self.device)
            neg_weights = torch.cat([
                torch.full((t.size(1),), 1.0 / t.size(1)) for t in neg_edges_list]).to(self.device)
            pos_neg_combined = torch.cat([graph_data.unique_edges, neg_edge_index], dim=1)
            labels = torch.cat([torch.ones(num_pos, device=self.device),
                                torch.zeros(neg_edge_index.size(1), device=self.device)])
            weights = torch.cat([torch.ones(num_pos, device=self.device), neg_weights])
            return {"mode": "all", "pos_neg_combined": pos_neg_combined, "labels": labels,
                    "weights": weights, "norm": float(num_pos + B)}

        neg_edges_tensor = repeat_pad_to_max_cols(neg_edges_list).to(self.device)
        _, _, max_cols = neg_edges_tensor.shape

        # Pre-generate all random negative-column indices for all epochs at once. Shape: (num_epochs, B)
        all_rand_indices = torch.randint(
            0, max_cols, (num_epochs, B), device=self.device, generator=generator)

        # Pre-allocate labels (ones for positives, zeros for the B sampled negatives).
        pos_labels = torch.ones(num_pos, device=self.device)
        neg_labels = torch.zeros(B, device=self.device)
        combined_labels = torch.cat([pos_labels, neg_labels], dim=0)

        return {"mode": "sampled", "neg_edges_tensor": neg_edges_tensor,
                "all_rand_indices": all_rand_indices, "labels": combined_labels, "B": B}

    def _prepare_memory_tensors(self, sampler, unique_edges, generator=None):
        """``efficient="memory"`` counterpart of _prepare_training_tensors.

        Keeps only the compact NegativeSampler; the random indices are drawn in _train_epoch, one
        epoch at a time, from the same generator (global RNG if None) and with the same shape per
        epoch as the rows of the up-front draw of "runtime" -- the same numbers on CPU.
        """
        sampler.to(self.device)
        num_pos = unique_edges.size(1)
        B = sampler.num_pairs
        if self.negatives == "all":
            neg_edge_index = sampler.all_negatives()
            # 1/n in double, then float32: the same values as torch.full((n,), 1.0 / n) in "runtime".
            neg_weights = torch.repeat_interleave(
                (1.0 / sampler.num_cands.double()).float(), sampler.num_cands)
            pos_neg_combined = torch.cat([unique_edges, neg_edge_index], dim=1)
            labels = torch.cat([torch.ones(num_pos, device=self.device),
                                torch.zeros(neg_edge_index.size(1), device=self.device)])
            weights = torch.cat([torch.ones(num_pos, device=self.device), neg_weights])
            return {"mode": "all", "pos_neg_combined": pos_neg_combined, "labels": labels,
                    "weights": weights, "norm": float(num_pos + B)}
        combined_labels = torch.cat([torch.ones(num_pos, device=self.device),
                                     torch.zeros(B, device=self.device)], dim=0)
        return {"mode": "sampled_memory", "sampler": sampler, "max_cols": sampler.max_cols,
                "generator": generator, "labels": combined_labels, "B": B}

    def _train_epoch(self, autoencoder, optimizer, graph_data, tensors, epoch):
        """Run one link-prediction training step and return the loss. Shared by train_gnn and CV."""
        gram_ref = getattr(autoencoder, "gram_reference", None)
        latent = None
        if tensors["mode"] == "all":
            pos_neg_similarities = autoencoder(graph_data.edge_index, tensors["pos_neg_combined"],
                                               return_latent=gram_ref is not None)
            if gram_ref is not None:
                pos_neg_similarities, latent = pos_neg_similarities
            loss = F.binary_cross_entropy(pos_neg_similarities, tensors["labels"],
                                          weight=tensors["weights"], reduction="sum") / tensors["norm"]
        else:
            # --- PART 1: SAMPLING ---
            B = tensors["B"]
            if tensors["mode"] == "sampled_memory":
                # Draw this epoch's indices now (same stream as the up-front draw of "runtime").
                current_indices = torch.randint(0, tensors["max_cols"], (B,), device=self.device,
                                                generator=tensors["generator"])
                neg_edge_index = tensors["sampler"].sample(current_indices)
            else:
                current_indices = tensors["all_rand_indices"][epoch]
                neg_edge_index = tensors["neg_edges_tensor"][
                    torch.arange(B, device=self.device), :, current_indices].T
            pos_neg_combined = torch.cat([graph_data.unique_edges, neg_edge_index], dim=1)

            # --- PART 2: FORWARD PASS ---
            pos_neg_similarities = autoencoder(graph_data.edge_index, pos_neg_combined,
                                               return_latent=gram_ref is not None)
            if gram_ref is not None:
                pos_neg_similarities, latent = pos_neg_similarities
            loss = F.binary_cross_entropy(pos_neg_similarities, tensors["labels"])

        # Anchoring of the trainable variable rows e_j to their initialization.
        var_anchor = getattr(autoencoder, "variable_anchor", None)
        if var_anchor is not None:
            ids = autoencoder.variable_embeddings_ids.to(var_anchor.device)
            drift = autoencoder.node_embeddings.weight[ids] - var_anchor
            loss = loss + self.variable_anchor_weight * drift.pow(2).sum(dim=1).mean()

        # Optional output Gram anchor on the sample nodes (nodes 0..num_samples-1).
        if gram_ref is not None:
            loss = loss + self.gram_anchor_weight * gram_discrepancy(
                latent[:gram_ref.shape[0]], gram_ref)

        # --- PART 3: BACKWARD & STEP ---
        optimizer.zero_grad()
        loss.backward()
        grad_mask = getattr(autoencoder, "encoding_grad_mask", None)
        if grad_mask is not None and autoencoder.node_embeddings.weight.grad is not None:
            autoencoder.node_embeddings.weight.grad.mul_(grad_mask)
        optimizer.step()
        return loss

    @torch.no_grad()
    def _initialize_encodings(self, model, graph_data):
        """Set the spectral encoding table, freeze its sample/value rows and set up the anchors."""
        weight = model.node_embeddings.weight
        table = spectral_encoding_table(
            graph_data.unique_edges, graph_data.num_samples, graph_data.num_nodes,
            model.node_to_embeddings, weight)
        weight.copy_(table.to(weight.device))
        var_ids = model.variable_embeddings_ids.to(weight.device)
        if self.variable_anchor_weight == float("inf"):
            weight.requires_grad_(False)
        else:
            # Only variable rows receive gradients (mask applied in _train_epoch). Adam has no
            # weight decay here, so rows with zero gradient stay exactly at their init.
            mask = torch.zeros(weight.shape[0], 1, device=weight.device)
            mask[var_ids] = 1.0
            model.register_buffer("encoding_grad_mask", mask)
            if self.variable_anchor_weight > 0:
                model.register_buffer("variable_anchor", weight[var_ids].detach().clone())
        if self.gram_anchor_weight > 0:
            reference = spectral_sample_embedding(
                graph_data.unique_edges, graph_data.num_samples, graph_data.num_nodes,
                min(self.gram_reference_components or weight.shape[1], weight.shape[1]))
            model.register_buffer("gram_reference", reference.to(weight.device))

    def _make_lr_scheduler(self, optimizer, num_epochs):
        """LR scheduler decaying from `lr` to 0 over `num_epochs` (None for a constant lr)."""
        if self.lr_schedule == "constant":
            return None
        if self.lr_schedule == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0.0)
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda e: max(0.0, 1.0 - e / num_epochs))

    def train_gnn(self, autoencoder, optimizer, graph_data):
        tensors = self._prepare_training_tensors(
            self._neg_edges_per_pair, graph_data, self.num_epochs)
        scheduler = self._make_lr_scheduler(optimizer, self.num_epochs)

        # Inside your training loop:
        for epoch in range(self.num_epochs):

            loss = self._train_epoch(autoencoder, optimizer, graph_data, tensors, epoch)
            if scheduler is not None:
                scheduler.step()

            if epoch % 10 == 0:
                print(f"Step {epoch}: loss = {loss.item()}")
                #print(f"Epoch {epoch} | Sample: {sample_time:.2f}ms | Forward: {forward_time:.2f}ms | Backward: {backward_time:.2f}ms")

            # Optional lightweight per-epoch hook (in-memory snapshots etc.). Skipped unless set.
            if self.epoch_callback is not None:
                self.epoch_callback(epoch + 1, autoencoder)

            # Optional embedding snapshots to CSV. Fully skipped (no cost, no prints) unless enabled.
            if self.embedding_csv_epochs > 0 and (epoch + 1) % self.embedding_csv_epochs == 0:
                self._save_embeddings_csv(autoencoder, graph_data, epoch + 1)

            if self.file_name and self.save_epochs > 0 and (epoch+1) % self.save_epochs == 0 and epoch > 0:
                # Save currently fitted decoder and embeddings to self.
                node_embeddings, _, _ = autoencoder.get_embeddings(graph_data.edge_index)
                self._all_embeddings = node_embeddings
                # Save trained decoder for later potential imputation.
                fitted_decoder = autoencoder.get_decoder()
                self._fitted_decoder = fitted_decoder
                
                # Move everything to CPU
                self._move_self_tensors("cpu")
                graph_data = graph_data.to("cpu")

                # Save checkpoint
                save_path = os.path.join(self.output_path, f"{self.file_name}_epoch_{epoch}.joblib")
                auc, ap = compute_roc(graph_data, self._negative_edge_chunks(), self._all_embeddings, self._fitted_decoder)
                self._auc = auc
                self._ap = ap
                joblib.dump(self, save_path)
                print(f"Saved checkpoint to {save_path}.")

                # Move back to GPU
                self._move_self_tensors(self.device)
                graph_data = graph_data.to(self.device)

    
    def _save_embeddings_csv(self, autoencoder, graph_data, epoch):
        """Snapshot the current sample/variable/bin embeddings to CSV files during training.

        Only called when `embedding_csv_epochs > 0`. Mirrors the DataFrame construction of
        `get_embeddings()` (same indices/columns), but operates on the mid-training model. The
        model is briefly put in eval mode for a clean extraction and its train mode is restored
        afterwards, so training itself is unaffected. Files are written to `output_path` (current
        directory if unset) as `{prefix}_{kind}_embeddings_epoch_{epoch}.csv`, where `{prefix}`
        is `file_name` when given, else "pome".
        """
        was_training = autoencoder.training
        node_embeddings, _, _ = autoencoder.get_embeddings(graph_data.edge_index)
        if was_training:
            autoencoder.train()
        # Same variable/bin representations as get_embeddings().
        W = autoencoder.node_embeddings.weight.detach().cpu()
        variable_matrix = W[autoencoder.variable_embeddings_ids.cpu()].numpy()
        bin_matrix = self._bin_matrix(W[autoencoder.bin_embedding_ids.cpu().long()], autoencoder)

        embedding_cols = [f'dim_{i}' for i in range(self.embedding_dimension)]

        sample_rows = list(self._sample_node_dict.values())
        sample_matrix = node_embeddings[sample_rows].detach().cpu().numpy()
        sample_df = pd.DataFrame(sample_matrix, index=list(self._X.columns), columns=embedding_cols)
        variable_df = pd.DataFrame(variable_matrix, index=self._variable_names, columns=embedding_cols)
        bin_df = pd.DataFrame(bin_matrix, index=self._cont_bin_names, columns=embedding_cols)

        prefix = self.file_name if self.file_name else "pome"
        out_dir = self.output_path if self.output_path else "."
        os.makedirs(out_dir, exist_ok=True)
        for kind, df in (("sample", sample_df), ("variable", variable_df), ("bin", bin_df)):
            df.to_csv(os.path.join(out_dir, f"{prefix}_{kind}_embeddings_epoch_{epoch}.csv"))
        print(f"Saved embedding CSVs for epoch {epoch} to {out_dir}.")

    def compute_node_embeddings(self, graph_data, variable_embeddings_ids, bin_embedding_ids):
        """Core function for fitting optimal node embeddings.
        """
        # Extract number of required embedding vectors.
        num_embeddings = int(torch.max(graph_data.node_to_embeddings))+1
        
        # Shift graph representation data to GPU if possible.
        graph_data = graph_data.to(self.device)
        variable_embeddings_ids = variable_embeddings_ids.to(self.device)
        bin_embedding_ids = bin_embedding_ids.to(self.device)

        # Init GraphAutoencoder model.
        self.model = GraphAutoencoder(num_embeddings=num_embeddings, 
                                      embedding_dim=self.embedding_dimension, 
                                      encoder_layer=self._encoder_layer(),
                                      node_to_embeddings_index=graph_data.node_to_embeddings,
                                      variable_embeddings_ids=variable_embeddings_ids,
                                      bin_embedding_ids=bin_embedding_ids).to(self.device)
        self._initialize_encodings(self.model, graph_data)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # Train model using link prediction loss.
        self.train_gnn(self.model, optimizer, graph_data)

        # Extract node embeddings from fitted model.
        self.model.eval()
        node_embeddings, variable_embeddings, bin_embeddings = self.model.get_embeddings(graph_data.edge_index)

        # Save trained decoder for later potential imputation.
        fitted_decoder = self.model.get_decoder().to('cpu')
        self._fitted_decoder = fitted_decoder

        # Run post-training validation, to check embedding quality.
        graph_data = graph_data.to('cpu')
        node_embeddings = node_embeddings.to('cpu')
        variable_embeddings = variable_embeddings.to('cpu')
        bin_embeddings = bin_embeddings.to('cpu')
        auc, ap = compute_roc(graph_data, self._negative_edge_chunks(), node_embeddings, fitted_decoder)

        return node_embeddings, variable_embeddings, bin_embeddings, auc, ap

    def data_to_graph(self, all_data, dtype_col: str, ignore_na, keep_na):

        # Extract sample and variable information from tabular df.
        data = all_data.copy()
        num_variables = len(data.index)
        samples = list(data.columns)
        samples.remove(dtype_col)
        variables = list(data.index)

        # Identify and bin numerical variables.
        continuous_vars = [var for var, row in data.iterrows() if (row[dtype_col] == 'numerical' or row[dtype_col] == "cont")]
        variable_types = data[dtype_col].to_list()
        data.drop(columns=[dtype_col], inplace=True)

        # Compute per-variable bin stats for later inductive inference on new samples.
        bin_stats = {}
        for var in continuous_vars:
            col = data.loc[var].copy().astype(float)
            valid = ~((col == ignore_na) | col.isin(keep_na) | col.isna())
            non_na = col[valid]
            if self.discretization_type == "z":
                if len(set(non_na)) == 1:
                    bin_stats[var] = {'type': 'z', 'mean': float(non_na.iloc[0]), 'std': 1.0}
                else:
                    bin_stats[var] = {'type': 'z', 'mean': float(non_na.mean()), 'std': float(non_na.std(ddof=0))}
            elif self.discretization_type == "nonlinear":
                if len(set(non_na)) == 1:
                    val = float(non_na.iloc[0])
                    bin_stats[var] = {'type': 'nonlinear', 'edges': np.array([-np.inf, val, np.inf])}
                else:
                    edges, _ = signed_power_bins(non_na.values, n_bins=self.bins_per_continuous)
                    bin_stats[var] = {'type': 'nonlinear', 'edges': edges}

        if self.discretization_type == "z":
            data.loc[continuous_vars] = data.loc[continuous_vars].apply(
                lambda row: bin_column_with_na_adjusted(row, self.bins_per_continuous, ignore_na, keep_na), axis=1)
        elif self.discretization_type == "nonlinear":
            data.loc[continuous_vars] = data.loc[continuous_vars].apply(
                lambda row: bin_column_non_linear(row, self.bins_per_continuous, ignore_na, keep_na), axis=1)
        else:
            raise ValueError(f"Unknown discretization mode: {self.discretization_type}")
        
        data[dtype_col] = variable_types
        
        # Create representing data structures for graph representation of tabular data.
        num_samples = len(samples)
        value_node_ids = {}
        sample_node_ids = {sample: idx for idx, sample in enumerate(samples)}
        edges = [[], []]
        num_nodes = num_samples
        var_value_dict = {var: set() for var in variables}

        # Record sample-variable pairs that actually possess positive edge, i.e. non-NA value.
        positive_edge_pairs = []        

        # Initialize node-to-embeddings index, storing which variable- and value-level embeddings
        # from the global embeddings matrix are supposed to be used.
        node_to_embeddings = {idx : [idx, idx] for _, idx in sample_node_ids.items()}
        
        variable_to_embeddings = {variable : idx+num_samples for idx, variable in enumerate(variables)}
        cont_bin_to_embeddings = {bin : bin+num_samples+num_variables for bin in range(self.bins_per_continuous)}
        na_bin_to_embeddings = {na : idx+num_samples+num_variables+self.bins_per_continuous for idx,na in enumerate(keep_na)}
        cat_bin_counter = self.bins_per_continuous + num_samples + num_variables + len(keep_na)
        cat_bins_to_embeddings = dict()

        # Column arrays read once instead of one data.loc[var, sample] lookup per cell (pandas
        # overhead of ~10 us each). Series._values is what .loc returns its scalar from, so the
        # values are the very same objects (same type, hence the same value labels).
        column_values = [data[sample]._values for sample in samples]
        continuous_set = set(continuous_vars)
        for row, var in enumerate(data.index):
            is_continuous = var in continuous_set
            for sample, column in zip(samples, column_values):
                value = column[row]
                if value == ignore_na:
                    continue

                value_label = f"{var}={value}"
                is_value_na = (value in keep_na)

                var_value_dict[var].add((value_label, not is_value_na))

                # Record positive sample-variable pair.
                positive_edge_pairs.append((var, sample, value_label))

                if value_label not in value_node_ids:
                    value_node_ids[value_label] = num_nodes
                    num_nodes += 1

                value_node_id = value_node_ids[value_label]
                sample_node_id = sample_node_ids[sample]

                edges[0].append(sample_node_id)
                edges[1].append(value_node_id)
                
                # Save node-to-embedding relationship for value nodes.
                if value in keep_na:
                    node_to_embeddings[value_node_id] = [variable_to_embeddings[var], na_bin_to_embeddings[value]]
                elif is_continuous:
                    node_to_embeddings[value_node_id] = [variable_to_embeddings[var], cont_bin_to_embeddings[value]]
                else:
                    if value_label in cat_bins_to_embeddings:
                        node_to_embeddings[value_node_id] = [variable_to_embeddings[var], cat_bins_to_embeddings[value_label]]
                    else:
                        cat_bins_to_embeddings[value_label] = cat_bin_counter
                        cat_bin_counter += 1
                        node_to_embeddings[value_node_id] = [variable_to_embeddings[var], cat_bins_to_embeddings[value_label]]
                    
        # Prepare node-to-embedding mapping for summing up corresponding embeddings per node.
        sorted_values = [
            node_to_embeddings[key] 
        for key in sorted(node_to_embeddings.keys())
        ]
        node_to_embedding_tensor = torch.tensor(sorted_values, dtype=torch.long)
        variable_embedding_ids = torch.tensor(list(variable_to_embeddings.values()), dtype=torch.long)
        cont_bin_embedding_ids = torch.tensor(list(cont_bin_to_embeddings.values()), dtype=torch.int)
        variable_names = list(variable_to_embeddings.keys())
        cont_bin_names = [f"bin_{value}" for value in cont_bin_to_embeddings.keys()]
        
        # Transform graph representation into PyTorch format.
        edge_index = torch.tensor(edges, dtype=torch.long)
        graph_data = Data(edge_index=edge_index)
        graph_data.unique_edges = edge_index
        graph_data = ToUndirected()(graph_data)
        graph_data.num_samples = num_samples
        graph_data.num_nodes = num_nodes
        graph_data.node_to_embeddings = node_to_embedding_tensor

        # Precompute all potential negative edges to later draw from. For each sample-variable pair that we have a
        # positive ege, we also record all possible negative edges (i.e. not for NA values).
        if getattr(self, "efficient", "runtime") == "memory":  # "runtime" for pickles from before the option existed
            # Compact pool instead of one tensor per pair (see utils.NegativeSampler).
            neg_edges_per_pair = NegativeSampler.from_pairs(
                positive_edge_pairs, var_value_dict, sample_node_ids, value_node_ids)
            positive_edge_pairs = []
        else:
            neg_edges_per_pair = dict()
        for var, sample, pos_value in positive_edge_pairs:
            negative_edges = [[], []]
            sample_id = sample_node_ids[sample]
            for value, is_not_value_na in var_value_dict[var]:
                value_id = value_node_ids[value]
                if value != pos_value and is_not_value_na:
                    negative_edges[0].append(sample_id)
                    negative_edges[1].append(value_id)
            neg_edges_per_pair[(sample, var, pos_value)] = (torch.tensor(negative_edges, dtype=torch.long, device=self.device))

        data.drop(columns=[dtype_col], inplace=True)
        return (data, graph_data, num_variables, sample_node_ids, value_node_ids,
                var_value_dict, neg_edges_per_pair, variable_names, variable_embedding_ids,
                cont_bin_names, cont_bin_embedding_ids, bin_stats)
