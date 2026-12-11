from pome.gnn_embedding import Embedder, make_deterministic
import pandas as pd
import torch
import os
import numpy as np
import pytest
import joblib
import tempfile
from contextlib import contextmanager


@contextmanager
def tempfile_path():
    with tempfile.TemporaryDirectory() as d:
        yield os.path.join(d, "e.joblib")

example_df = pd.read_csv("example.csv", index_col=0)
NA_ENCODING = -99.0
DIMENSION = 16
DEVICE = "cpu"
NUM_SAMPLES = len(example_df.columns)-1
NUM_VARS = len(example_df)
CONT_VARS = [v for v in example_df.index if example_df.loc[v, "type"] in ("numerical", "cont")]
SAMPLE_COLS = [c for c in example_df.columns if c != "type"]

def test_embedder_init():
    
    embedder = Embedder(epochs=100, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=True)
    
    assert embedder.epochs == 100
    assert embedder.device == "cpu"
    assert embedder.bins_per_continuous == 15
    assert embedder.non_informative_na == NA_ENCODING
    assert embedder.embedding_dimension == DIMENSION
    
def test_embedder_fit():
    embedder = Embedder(epochs=100, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE)
    embedder.fit(example_df)
    
    assert embedder._ap > 0
    assert isinstance(embedder._fitted_decoder, torch.nn.Module)
    assert embedder.return_ap_score() == embedder._ap
    assert isinstance(embedder.decision_function(example_df), np.ndarray)
    
def test_embedding_extraction():
    
    embedder = Embedder(epochs=50, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE)
    embedder.fit(example_df)
    sample_embeddings, var_embeddings, _ , _ = embedder.get_embeddings()
    
    assert isinstance(sample_embeddings, pd.DataFrame)
    assert len(sample_embeddings.columns)==DIMENSION
    assert len(sample_embeddings.index)==NUM_SAMPLES
    assert len(var_embeddings.columns)==DIMENSION
    assert len(var_embeddings.index)==NUM_VARS
    
def test_imputation():
    
    embedder = Embedder(epochs=50, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=True)
    embedder.fit(example_df)
    imputed_df = embedder.impute_all(na_value=NA_ENCODING)

    assert len(imputed_df.columns)==len(example_df.columns)-1
    assert len(imputed_df.index)==len(example_df.index)
    assert (imputed_df==NA_ENCODING).sum().sum()==0

    # impute_all builds its columns without per-sample table copies; every column must equal
    # what impute_sample returns for that sample, and impute_sample leaves other columns as is.
    for sample in list(imputed_df.columns)[:5]:
        single = embedder.impute_sample(sample, na_value=NA_ENCODING)
        pd.testing.assert_series_equal(single[sample], imputed_df[sample])
        others = [c for c in single.columns if c != sample]
        pd.testing.assert_frame_equal(single[others], embedder._X[others])
    
def test_deterministic():
    seed = 42
    make_deterministic(seed)
    assert os.environ["PYTHONHASHSEED"] == str(seed)
    
def test_epoch_checkpoints():
    embedder = Embedder(epochs=50, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=True,
                        file_name="test_checkpoint",
                        output_path=".",
                        epoch_checkpoints=40
                        )
    embedder.fit(example_df)
    assert any(f.endswith('.joblib') for f in os.listdir('.'))

def test_epoch_callback_snapshots():
    # epoch_callback fires once per epoch with a 1-indexed count and the live
    # model; a cloned state_dict reloaded into the final model must reproduce that
    # epoch's embeddings, and an earlier snapshot must differ.
    seen = []
    snaps = {}
    def cb(epoch, autoencoder):
        seen.append(epoch)
        if epoch in (25, 50):
            snaps[epoch] = {k: v.detach().clone()
                            for k, v in autoencoder.state_dict().items()}

    make_deterministic(42)
    embedder = Embedder(epochs=50, na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION, device=DEVICE,
                        epoch_callback=cb)
    embedder.fit(example_df)

    assert seen == list(range(1, 51))       # every epoch, 1-indexed, up to `epochs`
    assert set(snaps) == {25, 50}

    edge_index = embedder._graph_data.edge_index
    with torch.no_grad():
        final_nodes = embedder.model.get_embeddings(edge_index)[0]  # epoch-50 weights
        embedder.model.load_state_dict(snaps[50])
        nodes_50 = embedder.model.get_embeddings(edge_index)[0]
        embedder.model.load_state_dict(snaps[25])
        nodes_25 = embedder.model.get_embeddings(edge_index)[0]
    assert torch.allclose(nodes_50, final_nodes)        # last snapshot == final
    assert not torch.allclose(nodes_25, final_nodes)    # earlier snapshot differs

def test_epoch_callback_does_not_perturb_training():
    # The callback only observes; enabling it must not change the training result.
    def fit(cb):
        make_deterministic(42)
        e = Embedder(epochs=30, na_encoding=NA_ENCODING,
                     embedding_dimension=DIMENSION, device=DEVICE,
                     epoch_callback=cb)
        e.fit(example_df)
        return e.get_embeddings()[0].to_numpy()

    without = fit(None)
    with_cb = fit(lambda epoch, autoencoder: None)
    assert np.allclose(without, with_cb)

def test_nonlinear_discretization():
    
    embedder = Embedder(epochs=50, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        discretization_type="nonlinear")
    embedder.fit(example_df)
    assert embedder.return_ap_score() > 0
    
def test_bins_parameter():
    embedder = Embedder(epochs=10, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        discretization_type="z",
                        bins_per_continuous=11)
    embedder.fit(example_df)
    
    embedder = Embedder(epochs=10, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        discretization_type="z",
                        bins_per_continuous=7)
    embedder.fit(example_df)
    
    embedder = Embedder(epochs=50, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        discretization_type="z",
                        bins_per_continuous=3)
    embedder.fit(example_df)
    
    embedder = Embedder(epochs=50, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        discretization_type="z",
                        bins_per_continuous=2)
    with pytest.raises(ValueError):
            embedder.fit(example_df)
            
def test_embedding_extraction_failure():
    embedder = Embedder(epochs=50, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        )
    with pytest.raises(ValueError):
            embedder.get_embeddings()
            
def test_imputation_failure():
    embedder = Embedder(epochs=50, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=False)
    embedder.fit(example_df)
    with pytest.raises(ValueError):
        imputed_df = embedder.impute_all(na_value=NA_ENCODING)
        
def test_layer_failure():
    embedder = Embedder(epochs=50, 
                        na_encoding=NA_ENCODING, 
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=False,
                        layer_type="rubbish")
    with pytest.raises(ValueError):
        embedder.fit(example_df)
        
def test_discretization_failure():
    embedder = Embedder(epochs=50,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=False,
                        discretization_type="rubbish")
    with pytest.raises(ValueError):
        embedder.fit(example_df)

def _fit_embedder(epochs=50):
    """Helper: fit on the full dataset, return (embedder, last_sample_col)."""
    TYPE_COL = "type"
    sample_cols = [c for c in example_df.columns if c != TYPE_COL]
    embedder = Embedder(epochs=epochs,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE)
    embedder.fit(example_df)
    return embedder, sample_cols[-1]

def test_transform_new_samples():
    # Fit on full dataset; all categorical values are guaranteed to be seen.
    TYPE_COL = "type"
    sample_cols = [c for c in example_df.columns if c != TYPE_COL]
    embedder, _ = _fit_embedder(epochs=50)
    new_df = example_df[sample_cols[-2:] + [TYPE_COL]]

    new_embeddings = embedder.transform(new_df)

    assert isinstance(new_embeddings, pd.DataFrame)
    assert new_embeddings.shape == (2, DIMENSION)
    assert list(new_embeddings.index) == sample_cols[-2:]

def test_transform_before_fit():
    embedder = Embedder(epochs=10,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE)
    with pytest.raises(ValueError):
        embedder.transform(example_df)

def test_transform_variable_mismatch():
    embedder, held_out = _fit_embedder(epochs=10)

    new_df = example_df[[held_out, "type"]].drop(index="cont.4")
    with pytest.raises(ValueError, match="Variable mismatch"):
        embedder.transform(new_df)

def test_transform_unseen_category():
    embedder, held_out = _fit_embedder(epochs=10)

    # Inject a categorical value never seen during training (valid cats are 0–3).
    # The unseen value is treated as missing: no edge is added for it, but
    # transform() succeeds using the remaining observed features.
    new_df = example_df[[held_out, "type"]].copy()
    new_df.loc["cat", held_out] = 99.0
    result = embedder.transform(new_df)
    assert result.shape == (1, embedder.embedding_dimension)

def test_transform_empty_bin_remapping():
    embedder, held_out = _fit_embedder(epochs=10)

    # An extreme value lands in the highest z-score bin, which is empty with only
    # 10 training samples (|z| > 3.5 requires an outlier beyond 3.5 standard deviations).
    extreme_bin = embedder._get_bin_id("cont", 1000.0)
    assert f"cont={float(extreme_bin)}" not in embedder._value_node_dict

    remapped = embedder._remap_to_populated_bin("cont", extreme_bin)
    assert remapped is not None
    assert f"cont={float(remapped)}" in embedder._value_node_dict

    # transform() must succeed via remapping rather than raising or dropping.
    new_df = example_df[[held_out, "type"]].copy()
    new_df.loc["cont", held_out] = 1000.0
    new_embeddings = embedder.transform(new_df)
    assert new_embeddings.shape == (1, DIMENSION)

def test_impute_sample_failure():
    embedder = Embedder(epochs=10,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=False)
    embedder.fit(example_df)
    with pytest.raises(ValueError):
        embedder.impute_sample("sample0", NA_ENCODING)

def test_transform_nonlinear_discretization():
    TYPE_COL = "type"
    sample_cols = [c for c in example_df.columns if c != TYPE_COL]
    embedder = Embedder(epochs=50,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        discretization_type="nonlinear")
    embedder.fit(example_df)
    new_df = example_df[[sample_cols[-1], TYPE_COL]]
    new_embeddings = embedder.transform(new_df)
    assert new_embeddings.shape == (1, DIMENSION)

def test_transform_extra_variable():
    embedder, held_out = _fit_embedder(epochs=10)
    new_df = example_df[[held_out, "type"]].copy()
    new_df.loc["extra_var"] = [0.0, "numerical"]
    with pytest.raises(ValueError, match="Variable mismatch"):
        embedder.transform(new_df)

def test_transform_nan_in_input():
    embedder, held_out = _fit_embedder(epochs=10)
    new_df = example_df[[held_out, "type"]].copy()
    new_df.loc["cont", held_out] = np.nan
    with pytest.raises(ValueError, match="Actual NA entry"):
        embedder.transform(new_df)

def test_transform_all_na_input():
    embedder, held_out = _fit_embedder(epochs=10)
    new_df = example_df[[held_out, "type"]].copy()
    new_df.loc[:, held_out] = NA_ENCODING
    with pytest.raises(ValueError, match="No valid edges"):
        embedder.transform(new_df)

def test_transform_one_edgeless_sample_raises():
    # Even a single edgeless sample (all values missing) among otherwise valid samples
    # must raise: it carries no signal for the encoder.
    TYPE_COL = "type"
    sample_cols = [c for c in example_df.columns if c != TYPE_COL]
    embedder, _ = _fit_embedder(epochs=10)
    new_df = example_df[sample_cols[:2] + [TYPE_COL]].copy()
    new_df.loc[:, sample_cols[0]] = NA_ENCODING  # first sample edgeless, second valid
    with pytest.raises(ValueError, match="No valid edges"):
        embedder.transform(new_df)

def test_constant_continuous_variable_z():
    # A continuous variable with a single unique value triggers the zscore constant-var
    # fallback in both data_to_graph (line 503) and bin_column_with_na_adjusted (utils 62-63).
    const_df = example_df.copy()
    sample_cols = [c for c in const_df.columns if c != "type"]
    const_df.loc["cont", sample_cols] = 0.5
    embedder = Embedder(epochs=10,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        discretization_type="z")
    embedder.fit(const_df)
    assert embedder._ap >= 0

def test_constant_continuous_variable_nonlinear():
    # Same scenario with nonlinear discretization covers lines 508-509 and utils 120-121.
    const_df = example_df.copy()
    sample_cols = [c for c in const_df.columns if c != "type"]
    const_df.loc["cont", sample_cols] = 0.5
    embedder = Embedder(epochs=10,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        discretization_type="nonlinear")
    embedder.fit(const_df)
    assert embedder._ap >= 0

def test_informative_na_z():
    # Informative NAs get their own embedding slot (gnn line 572, utils line 80).
    INFORMATIVE_NA = -88.0
    inf_df = example_df.copy()
    sample_cols = [c for c in inf_df.columns if c != "type"]
    inf_df.loc["cont", sample_cols[0]] = INFORMATIVE_NA
    embedder = Embedder(epochs=10,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        informative_nas=[INFORMATIVE_NA],
                        discretization_type="z")
    embedder.fit(inf_df)
    assert embedder._ap >= 0

def _regression_embedder(discretization_type="z", epochs=50):
    return Embedder(epochs=epochs,
                    na_encoding=NA_ENCODING,
                    embedding_dimension=DIMENSION,
                    device=DEVICE,
                    enable_imputation=True,
                    discretization_type=discretization_type)

def test_regression_imputation_z():
    embedder = _regression_embedder("z")
    embedder.fit(example_df)
    imputed_df = embedder.impute_all(na_value=NA_ENCODING)

    assert imputed_df.shape == (NUM_VARS, NUM_SAMPLES)
    assert (imputed_df == NA_ENCODING).sum().sum() == 0
    assert isinstance(embedder._value_regressor, torch.nn.Module)

def test_regression_imputation_nonlinear():
    embedder = _regression_embedder("nonlinear")
    embedder.fit(example_df)
    imputed_df = embedder.impute_all(na_value=NA_ENCODING)

    assert (imputed_df == NA_ENCODING).sum().sum() == 0
    # Every continuous variable observed in training gets standardization stats.
    assert all(v in embedder._reg_target_stats for v in CONT_VARS)

def test_imputation_fits_regressor_by_default():
    # Enabling imputation with continuous variables always trains the regression head.
    embedder = Embedder(epochs=50,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=True)
    embedder.fit(example_df)
    assert isinstance(embedder._value_regressor, torch.nn.Module)
    imputed_df = embedder.impute_all(na_value=NA_ENCODING)
    assert (imputed_df == NA_ENCODING).sum().sum() == 0

def test_regression_output_finite():
    embedder = _regression_embedder("z")
    embedder.fit(example_df)
    imputed_df = embedder.impute_all(na_value=NA_ENCODING)
    cont_cells = imputed_df.loc[CONT_VARS, SAMPLE_COLS].to_numpy(dtype=float)
    assert np.isfinite(cont_cells).all()

def test_regression_without_imputation():
    embedder = Embedder(epochs=50,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        enable_imputation=False)
    embedder.fit(example_df)
    assert not hasattr(embedder, "_value_regressor")
    with pytest.raises(ValueError):
        embedder.impute_all(na_value=NA_ENCODING)

def test_regressor_persistence(tmp_path):
    make_deterministic(42)
    embedder = _regression_embedder("z")
    embedder.fit(example_df)
    before = embedder.impute_all(na_value=NA_ENCODING)

    path = tmp_path / "reg_embedder.joblib"
    joblib.dump(embedder, path)
    reloaded = joblib.load(path)
    after = reloaded.impute_all(na_value=NA_ENCODING)

    assert isinstance(reloaded._value_regressor, torch.nn.Module)
    pd.testing.assert_frame_equal(before, after)

def test_informative_na_nonlinear():
    # Same with nonlinear discretization covers utils line 133.
    INFORMATIVE_NA = -88.0
    inf_df = example_df.copy()
    sample_cols = [c for c in inf_df.columns if c != "type"]
    inf_df.loc["cont", sample_cols[0]] = INFORMATIVE_NA
    embedder = Embedder(epochs=10,
                        na_encoding=NA_ENCODING,
                        embedding_dimension=DIMENSION,
                        device=DEVICE,
                        informative_nas=[INFORMATIVE_NA],
                        discretization_type="nonlinear")
    embedder.fit(inf_df)
    assert embedder._ap >= 0


# --- Inductive mode: training budget and early stopping --------------------------------------

def test_inductive_default_budget():
    # epochs=None resolves to 2000, transductive and inductive; an explicit value wins.
    assert Embedder().num_epochs == 2000
    assert Embedder(inductive=True).num_epochs == 2000
    assert Embedder(inductive=True, epochs=30).num_epochs == 30
    assert Embedder(epochs=30).num_epochs == 30
    with pytest.raises(ValueError):
        Embedder(epochs=0)
    for bad in (dict(cv_folds=1), dict(cv_eval_every=0), dict(stopping_tol=-0.1),
                dict(stopping_patience=0), dict(stopping_smoothing=0.0)):
        with pytest.raises(ValueError):
            Embedder(**bad)


def test_early_stopping_rule():
    from pome.utils import EarlyStopping
    # Smoothing 1 = raw signal. Default mode "max", absolute tol: improves until epoch 30 (0.8),
    # 0.805 is not more than 0.01 better, then 2 more checks without improvement -> stop.
    rule = EarlyStopping(tol=0.01, patience=3, smoothing=1.0)
    stops = [rule.update(e, v) for e, v in
             zip([10, 20, 30, 40, 50, 60, 70], [0.6, 0.7, 0.8, 0.805, 0.79, 0.75, 0.95])]
    assert stops == [False, False, False, False, False, True, True]
    assert rule.selected_epoch(2000) == 30
    # "min" mode with a relative tolerance (a loss).
    rule = EarlyStopping(tol=0.02, patience=2, smoothing=1.0, mode="min", relative=True)
    stops = [rule.update(e, v) for e, v in zip([10, 20, 30, 40, 50], [1.0, 0.9, 0.89, 0.95, 0.5])]
    assert stops == [False, False, False, True, True] and rule.selected_epoch(2000) == 20
    # Exponential smoothing: s = a * v + (1 - a) * s, started at the first value; NaN ignored.
    rule = EarlyStopping(tol=0.0, patience=5, smoothing=0.5)
    for e, v in zip([10, 20, 30], [0.0, 1.0, float("nan")]):
        rule.update(e, v)
    assert rule.smoothed == pytest.approx(0.5) and rule.best_epoch == 20
    # No finite value: the budget.
    rule = EarlyStopping()
    rule.update(10, float("nan"))
    assert rule.selected_epoch(2000) == 2000
    with pytest.raises(ValueError):
        EarlyStopping(mode="median")


def test_inductive_early_stopping_selects_and_trains_epochs():
    # The CV selects a number of epochs <= budget (a multiple of cv_eval_every); the final model is
    # trained exactly like a plain fit with that many epochs, and transform() works.
    make_deterministic(42)
    ind = Embedder(epochs=60, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                   device=DEVICE, inductive=True, cv_eval_every=5)
    ind.fit(example_df)
    sel = ind.num_epochs
    assert ind.max_epochs == 60 and 5 <= sel <= 60 and sel % 5 == 0
    trace = ind._cv_trace
    assert list(trace.columns) == ["epoch", "val_auc", "val_auc_smoothed"]
    assert trace["val_auc"].between(0, 1).all() and trace["epoch"].max() <= 60
    make_deterministic(42)
    plain = Embedder(epochs=sel, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                     device=DEVICE, layer_type="GAT")
    plain.fit(example_df)
    assert np.array_equal(ind.get_embeddings()[0].to_numpy(), plain.get_embeddings()[0].to_numpy())
    assert ind.transform(example_df[SAMPLE_COLS[-2:] + ["type"]]).shape == (2, DIMENSION)


def test_inductive_without_early_stopping_trains_full_budget():
    # early_stopping=False: inductive=True only changes the default budget and layer (GAT), so with
    # the same epochs, layer and seed it trains exactly like a plain fit.
    def fit(**kw):
        make_deterministic(42)
        e = Embedder(epochs=20, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                     device=DEVICE, **kw)
        e.fit(example_df)
        return e
    ind, plain = fit(inductive=True, early_stopping=False), fit(layer_type="GAT")
    assert ind.num_epochs == 20 and not hasattr(ind, "_cv_trace")
    assert np.array_equal(ind.get_embeddings()[0].to_numpy(), plain.get_embeddings()[0].to_numpy())
    assert ind.transform(example_df[SAMPLE_COLS[-2:] + ["type"]]).shape == (2, DIMENSION)


# ---------------------------------------------------------------------------------------------
# Variable / bin / value-node embeddings
# ---------------------------------------------------------------------------------------------

def _fitted_embedder(seed=0, **kwargs):
    make_deterministic(seed)
    embedder = Embedder(epochs=50, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                        device=DEVICE, **kwargs)
    embedder.fit(example_df)
    return embedder


def test_variable_embeddings_are_learned_encodings_with_fixed_value_rows():
    embedder = _fitted_embedder()  # defaults: frozen value rows, trainable anchored e_j
    _, var_df, _, _ = embedder.get_embeddings()
    learned = embedder.model.node_embeddings.weight.detach().cpu()[
        embedder.model.variable_embeddings_ids.cpu()].numpy()
    np.testing.assert_allclose(var_df.to_numpy(), learned, atol=1e-6)


def test_value_node_embeddings_levels():
    embedder = _fitted_embedder()
    latent = embedder.get_value_node_embeddings(level="latent")
    inputs = embedder.get_value_node_embeddings(level="input")
    assert list(latent.index) == list(embedder._value_node_dict.keys())
    assert latent.shape == inputs.shape and latent.shape[1] == DIMENSION
    np.testing.assert_allclose(np.linalg.norm(inputs.to_numpy(), axis=1), 1, atol=1e-5)
    row = embedder._value_node_dict[latent.index[0]]
    np.testing.assert_allclose(latent.iloc[0].to_numpy(), embedder._all_embeddings[row].numpy())
    with pytest.raises(ValueError):
        embedder.get_value_node_embeddings(level="foo")


def test_regressor_uses_learned_variable_encodings():
    embedder = _fitted_embedder(enable_imputation=True)
    _, var_df, _, _ = embedder.get_embeddings()
    assert embedder._reg_variable_features
    for var, feat in embedder._reg_variable_features.items():
        np.testing.assert_allclose(feat.numpy(), var_df.loc[var].to_numpy(), atol=1e-6)


def test_embeddings_are_learned_encodings():
    embedder = _fitted_embedder()
    _, var_df, bin_df, _ = embedder.get_embeddings()
    W = embedder.model.node_embeddings.weight.detach().cpu()
    np.testing.assert_allclose(var_df.to_numpy(),
                               W[embedder.model.variable_embeddings_ids.cpu()].numpy(), atol=1e-6)
    used = embedder._used_bin_mask().numpy()
    bins = W[embedder.model.bin_embedding_ids.cpu().long()].numpy()
    assert used.any()
    np.testing.assert_allclose(bin_df.to_numpy()[used], bins[used], atol=1e-6)
    assert np.isnan(bin_df.to_numpy()[~used]).all()


def test_training_noise_options_validated():
    with pytest.raises(ValueError):
        Embedder(lr_schedule="step")
    with pytest.raises(ValueError):
        Embedder(negatives="some")


@pytest.mark.parametrize("schedule", ["cosine", "linear"])
def test_lr_schedule_decays_to_zero(schedule):
    make_deterministic(0)
    embedder = Embedder(epochs=40, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                        device=DEVICE, lr=0.01, lr_schedule=schedule)
    # Record the lr the optimizer uses in each training epoch.
    seen = []
    orig = embedder._train_epoch
    def spy(autoencoder, optimizer, *args):
        seen.append(optimizer.param_groups[0]["lr"])
        return orig(autoencoder, optimizer, *args)
    embedder._train_epoch = spy
    embedder.fit(example_df)
    assert len(seen) == 40
    assert seen[0] == pytest.approx(0.01)
    assert all(a >= b for a, b in zip(seen, seen[1:]))
    assert seen[-1] < 0.01 * 0.05


def test_all_negatives_loss_is_expectation_of_sampled_loss():
    import torch.nn.functional as F
    from pome.models import GraphAutoencoder
    make_deterministic(0)
    # efficient="runtime": the expectation below is built from its per-pair negative tensors.
    e = Embedder(embedding_dimension=8, epochs=1, na_encoding=NA_ENCODING, negatives="all",
                 efficient="runtime")
    out = e.data_to_graph(example_df, dtype_col="type", ignore_na=NA_ENCODING, keep_na=[])
    graph, neg = out[1], out[6]
    model = GraphAutoencoder(int(graph.node_to_embeddings.max()) + 1, 8, "GAT",
                             graph.node_to_embeddings, out[8], out[10])
    t_all = e._prepare_training_tensors(neg, graph, 1)
    with torch.no_grad():
        p = model(graph.edge_index, t_all["pos_neg_combined"])
        loss_all = F.binary_cross_entropy(p, t_all["labels"], weight=t_all["weights"],
                                          reduction="sum") / t_all["norm"]
        # Expectation of the sampled loss with a uniform choice among each pair's alternatives.
        pos = model(graph.edge_index, graph.unique_edges)
        pairs = [t for t in neg.values() if t.numel() > 0]
        neg_terms = [F.binary_cross_entropy(model(graph.edge_index, t), torch.zeros(t.size(1)))
                     for t in pairs]
        expected = (F.binary_cross_entropy(pos, torch.ones_like(pos), reduction="sum")
                    + torch.stack(neg_terms).sum()) / (pos.numel() + len(pairs))
    assert loss_all.item() == pytest.approx(expected.item(), rel=1e-5)


def test_all_negatives_fit_is_reproducible_and_supports_inductive():
    def fit(**kw):
        make_deterministic(3)
        e = Embedder(epochs=30, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                     device=DEVICE, negatives="all", lr_schedule="cosine", **kw)
        e.fit(example_df)
        return e
    a, b = fit(), fit()
    assert np.allclose(a.get_embeddings()[0].to_numpy(), b.get_embeddings()[0].to_numpy())
    ind = fit(inductive=True)
    assert ind.get_embeddings()[0].shape == (NUM_SAMPLES, DIMENSION)
    assert ind.transform(example_df[SAMPLE_COLS[:2] + ["type"]]).shape == (2, DIMENSION)


def test_spectral_init_validated_and_deterministic():
    from pome.models import GraphAutoencoder
    inputs = []
    for seed in (0, 1):
        make_deterministic(seed)
        e = Embedder(embedding_dimension=8, epochs=1, na_encoding=NA_ENCODING)
        out = e.data_to_graph(example_df, dtype_col="type", ignore_na=NA_ENCODING, keep_na=[])
        graph = out[1]
        model = GraphAutoencoder(int(graph.node_to_embeddings.max()) + 1, 8, "GAT",
                                 graph.node_to_embeddings, out[8], out[10])
        e._initialize_encodings(model, graph)
        W = model.node_embeddings.weight.detach()
        n2e = graph.node_to_embeddings
        h0 = W[n2e[:, 0]] + W[n2e[:, 1]]
        inputs.append(h0 / h0.norm(dim=1, keepdim=True))
    # Node inputs no longer depend on the seed.
    assert torch.allclose(inputs[0], inputs[1], atol=1e-6)
    # Sample rows are unit-length spectral coordinates.
    assert torch.allclose(W[:graph.num_samples].norm(dim=1),
                          torch.ones(graph.num_samples), atol=1e-5)


def test_spectral_init_fit_and_transform():
    make_deterministic(0)
    e = Embedder(epochs=30, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                 device=DEVICE, inductive=True)
    e.fit(example_df)
    emb = e.get_embeddings()[0]
    assert emb.shape == (NUM_SAMPLES, DIMENSION) and np.isfinite(emb.to_numpy()).all()
    new_df = example_df[SAMPLE_COLS[:2] + ["type"]]
    assert e.transform(new_df).shape == (2, DIMENSION)


def test_only_variable_rows_are_trained():
    make_deterministic(0)
    e = Embedder(epochs=40, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                 device=DEVICE)
    init = {}
    orig = e._initialize_encodings
    def spy(model, graph):
        orig(model, graph)
        init["w"] = model.node_embeddings.weight.detach().clone()
    e._initialize_encodings = spy
    e.fit(example_df)
    moved = (e.model.node_embeddings.weight.detach() - init["w"]).norm(dim=1) > 0
    var_rows = torch.zeros_like(moved)
    var_rows[e.model.variable_embeddings_ids.cpu()] = True
    assert moved[var_rows].any()
    assert not moved[~var_rows].any()
    del e._initialize_encodings  # drop the test spy before pickling
    with tempfile_path() as path:
        joblib.dump(e, path)
        assert joblib.load(path).get_embeddings()[1].shape == e.get_embeddings()[1].shape


def test_variable_anchor_weight_limits_variable_drift():
    def drift(w):
        make_deterministic(0)
        e = Embedder(epochs=40, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                     device=DEVICE, variable_anchor_weight=w)
        init = {}
        orig = e._initialize_encodings
        def spy(model, graph):
            orig(model, graph)
            init["w"] = model.node_embeddings.weight.detach().clone()
        e._initialize_encodings = spy
        e.fit(example_df)
        ids = e.model.variable_embeddings_ids.cpu()
        return (e.model.node_embeddings.weight.detach().cpu()[ids] - init["w"].cpu()[ids]).norm().item()
    with pytest.raises(ValueError):
        Embedder(variable_anchor_weight=-1.0)
    free, anchored, frozen = drift(0.0), drift(100.0), drift(float("inf"))
    assert frozen == 0.0
    assert anchored < free


def test_gram_discrepancy_matches_direct_formula():
    from pome.utils import gram_discrepancy
    g = torch.Generator().manual_seed(0)
    Z, X = torch.randn(20, 6, generator=g), torch.randn(20, 4, generator=g)
    direct = ((Z @ Z.T - X @ X.T) ** 2).mean()
    assert torch.allclose(gram_discrepancy(Z, X), direct, rtol=1e-5)
    Q, _ = torch.linalg.qr(torch.randn(6, 6, generator=g))
    assert torch.allclose(gram_discrepancy(Z @ Q, X), direct, rtol=1e-4)


def test_gram_anchor_pulls_output_geometry_to_spectral_reference():
    from pome.utils import gram_discrepancy, spectral_sample_embedding
    with pytest.raises(ValueError):
        Embedder(gram_anchor_weight=-1.0)
    with pytest.raises(ValueError):
        Embedder(gram_anchor_weight=float("inf"))

    def discrepancy(weight):
        make_deterministic(0)
        e = Embedder(epochs=60, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                     device=DEVICE, gram_anchor_weight=weight)
        e.fit(example_df)
        assert (getattr(e.model, "gram_reference", None) is not None) == (weight > 0)
        g = e._graph_data
        ref = spectral_sample_embedding(g.unique_edges, g.num_samples, g.num_nodes, DIMENSION)
        Z = torch.tensor(e.get_embeddings()[0].to_numpy(), dtype=torch.float32)
        Z = Z / Z.norm(dim=1, keepdim=True)
        return gram_discrepancy(Z, ref).item()

    assert discrepancy(10.0) < discrepancy(0.0)


def test_gram_anchor_with_inductive_transform():
    make_deterministic(0)
    e = Embedder(epochs=30, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                 device=DEVICE, gram_anchor_weight=1.0, inductive=True)
    e.fit(example_df)
    assert np.isfinite(e.get_embeddings()[0].to_numpy()).all()
    assert e.transform(example_df[SAMPLE_COLS[:2] + ["type"]]).shape == (2, DIMENSION)


def test_zero_gat_output_does_not_produce_nan():
    from pome.models import GraphAutoencoder
    e = Embedder(embedding_dimension=8, epochs=1, na_encoding=NA_ENCODING)
    out = e.data_to_graph(example_df, dtype_col="type", ignore_na=NA_ENCODING, keep_na=[])
    graph = out[1]
    model = GraphAutoencoder(int(graph.node_to_embeddings.max()) + 1, 8, "GAT",
                             graph.node_to_embeddings, out[8], out[10])
    model.encoder.forward = lambda x, edge_index: torch.zeros_like(x)  # all nodes dead
    preds, latent = model(graph.edge_index, graph.unique_edges, return_latent=True)
    assert torch.isfinite(preds).all() and torch.isfinite(latent).all()
    assert torch.isfinite(model.get_embeddings(graph.edge_index)[0]).all()


def test_zero_input_row_does_not_produce_nan():
    # A sample whose values are all masked has an all-zero spectral input row (seen on MIMIC
    # with 50% masking); the input normalization must not turn it into NaN.
    from pome.models import GraphAutoencoder
    e = Embedder(embedding_dimension=8, epochs=1, na_encoding=NA_ENCODING)
    out = e.data_to_graph(example_df, dtype_col="type", ignore_na=NA_ENCODING, keep_na=[])
    graph = out[1]
    model = GraphAutoencoder(int(graph.node_to_embeddings.max()) + 1, 8, "GAT",
                             graph.node_to_embeddings, out[8], out[10])
    with torch.no_grad():
        model.node_embeddings.weight.zero_()  # every input row is zero
    preds, latent = model(graph.edge_index, graph.unique_edges, return_latent=True)
    preds.sum().backward()
    assert torch.isfinite(preds).all() and torch.isfinite(latent).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert torch.isfinite(model.get_embeddings(graph.edge_index)[0]).all()


def test_gram_reference_components_selects_top_k():
    from pome.utils import spectral_sample_embedding
    for bad in (0, -1, 2.5, "2"):
        with pytest.raises(ValueError):
            Embedder(gram_reference_components=bad)
    make_deterministic(0)
    e = Embedder(epochs=20, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION, device=DEVICE,
                 gram_anchor_weight=10.0,
                 gram_reference_components=2, inductive=True)
    e.fit(example_df)
    g = e._graph_data
    ref = e.model.gram_reference.cpu()
    assert ref.shape == (g.num_samples, 2)
    assert torch.allclose(ref, spectral_sample_embedding(g.unique_edges, g.num_samples,
                                                         g.num_nodes, 2))
    assert np.isfinite(e.get_embeddings()[0].to_numpy()).all()



# ---------------------------------------------------------------- efficient="runtime" vs "memory"
#
# efficient="memory" must reproduce efficient="runtime" exactly (on CPU): same negative pool, same
# per-epoch negatives, same fitted model, same global RNG state afterwards.

INFORMATIVE_NA = -88.0


def _informative_na_df():
    """example_df with informative NAs in a categorical and a continuous variable (NA positives)."""
    df = example_df.copy()
    df.loc["cat", SAMPLE_COLS[0]] = INFORMATIVE_NA
    df.loc["cat.1", SAMPLE_COLS[1]] = INFORMATIVE_NA
    df.loc["cont", SAMPLE_COLS[2]] = INFORMATIVE_NA
    return df


def _negative_pools(df, keep_na=()):
    runtime = Embedder(na_encoding=NA_ENCODING, efficient="runtime").data_to_graph(
        df, dtype_col="type", ignore_na=NA_ENCODING, keep_na=list(keep_na))
    memory = Embedder(na_encoding=NA_ENCODING, efficient="memory").data_to_graph(
        df, dtype_col="type", ignore_na=NA_ENCODING, keep_na=list(keep_na))
    return runtime, memory


def test_efficient_validated():
    assert Embedder().efficient == "memory"
    assert Embedder(efficient="runtime").efficient == "runtime"
    assert Embedder(efficient="memory").efficient == "memory"
    with pytest.raises(ValueError):
        Embedder(efficient="fast")


@pytest.mark.parametrize("informative", [False, True])
def test_memory_negative_pool_matches_runtime_pool(informative):
    from pome.utils import NegativeSampler, repeat_pad_to_max_cols
    df, keep_na = (_informative_na_df(), [INFORMATIVE_NA]) if informative else (example_df, [])
    runtime, memory = _negative_pools(df, keep_na)
    pairs, sampler = runtime[6], memory[6]
    assert isinstance(pairs, dict) and isinstance(sampler, NegativeSampler)
    # Everything else data_to_graph returns is unchanged.
    assert torch.equal(runtime[1].edge_index, memory[1].edge_index)
    assert runtime[3] == memory[3] and runtime[4] == memory[4]

    # All negatives, in the same pair order (the order compute_roc and negatives="all" see).
    nonempty = [t for t in pairs.values() if t.numel() > 0]
    assert sampler.num_pairs == len(nonempty)
    assert torch.equal(sampler.all_negatives(), torch.cat(list(pairs.values()), dim=1))
    assert torch.equal(torch.cat(list(sampler.chunks(max_negatives=7)), dim=1),
                       sampler.all_negatives())

    # Same negative for every possible random index (incl. the cyclic padding of short pairs).
    padded = repeat_pad_to_max_cols(nonempty)
    assert sampler.max_cols == padded.shape[2]
    rows = torch.arange(sampler.num_pairs)
    for r in range(sampler.max_cols):
        idx = torch.full((sampler.num_pairs,), r, dtype=torch.long)
        assert torch.equal(sampler.sample(idx), padded[rows, :, idx].T)


def test_memory_mode_draws_negatives_per_epoch():
    runtime, memory = _negative_pools(example_df)
    epochs = 25
    t_run = Embedder(efficient="runtime")._prepare_training_tensors(runtime[6], runtime[1], epochs)
    t_mem = Embedder(efficient="memory")._prepare_training_tensors(memory[6], memory[1], epochs)
    # Runtime pre-draws an (epochs x #pairs) index tensor; memory keeps no per-epoch state.
    assert t_run["all_rand_indices"].shape == (epochs, t_run["B"])
    assert "all_rand_indices" not in t_mem and "neg_edges_tensor" not in t_mem
    assert torch.equal(t_run["labels"], t_mem["labels"])


def _fit_pair(df=example_df, seed=7, **kw):
    """Fit the same configuration with both efficient modes; return (runtime, memory, rng states)."""
    fits, states = [], []
    for efficient in ("runtime", "memory"):
        make_deterministic(seed)
        e = Embedder(**{"epochs": 30, **kw}, na_encoding=NA_ENCODING,
                     embedding_dimension=DIMENSION, device=DEVICE, efficient=efficient)
        e.fit(df)
        fits.append(e)
        states.append(torch.get_rng_state())
    return fits[0], fits[1], states


def _assert_identical_fits(a, b):
    for x, y in zip(a.get_embeddings()[:3], b.get_embeddings()[:3]):
        pd.testing.assert_frame_equal(x, y, check_exact=True)
    for (name, p), (_, q) in zip(a.model.state_dict().items(), b.model.state_dict().items()):
        assert torch.equal(p.cpu(), q.cpu()), name
    assert a._auc == b._auc and a._ap == b._ap


@pytest.mark.parametrize("negatives", ["sampled", "all"])
def test_memory_fit_identical_to_runtime(negatives):
    a, b, (s_a, s_b) = _fit_pair(negatives=negatives)
    _assert_identical_fits(a, b)
    # Global RNG left in the same state, so anything drawn after fit() is unaffected too.
    assert torch.equal(s_a, s_b)


def test_memory_fit_identical_to_runtime_with_informative_nas_and_imputation():
    df = _informative_na_df()
    a, b, _ = _fit_pair(df, informative_nas=[INFORMATIVE_NA], enable_imputation=True,
                        discretization_type="nonlinear")
    _assert_identical_fits(a, b)
    pd.testing.assert_frame_equal(a.impute_all(na_value=NA_ENCODING),
                                  b.impute_all(na_value=NA_ENCODING), check_exact=True)


def test_memory_inductive_cv_identical_to_runtime():
    a, b, _ = _fit_pair(epochs=40, inductive=True, cv_eval_every=5, stopping_patience=2)
    assert a.num_epochs == b.num_epochs
    pd.testing.assert_frame_equal(a._cv_trace, b._cv_trace, check_exact=True)
    _assert_identical_fits(a, b)
    new = example_df[SAMPLE_COLS[:3] + ["type"]]
    pd.testing.assert_frame_equal(a.transform(new), b.transform(new), check_exact=True)


def test_memory_mode_checkpoint_roundtrip(tmp_path):
    e = Embedder(epochs=20, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION, device=DEVICE,
                 efficient="memory", file_name="mem", output_path=str(tmp_path),
                 epoch_checkpoints=10)
    e.fit(example_df)
    loaded = joblib.load(tmp_path / "mem_epoch_9.joblib")
    assert loaded.efficient == "memory" and 0 <= loaded._auc <= 1


# ---------------------------------------------------------------------------- GNN layer type

def test_default_layer_type_depends_on_inductive():
    assert Embedder()._encoder_layer() == "SAGE"
    assert Embedder(enable_imputation=True)._encoder_layer() == "SAGE"
    assert Embedder(inductive=True)._encoder_layer() == "GAT"
    assert Embedder(inductive=True, enable_imputation=True)._encoder_layer() == "GAT"
    assert Embedder(layer_type="gat")._encoder_layer() == "GAT"
    assert Embedder(inductive=True, layer_type="sage")._encoder_layer() == "SAGE"
    with pytest.raises(ValueError):
        Embedder(layer_type="GIN")._encoder_layer()


@pytest.mark.parametrize("layer_type", ["GAT", "GCN", "SAGE"])
def test_layer_types_fit_impute_and_transform(layer_type):
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv
    make_deterministic(0)
    e = Embedder(epochs=20, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                 device=DEVICE, layer_type=layer_type, enable_imputation=True)
    e.fit(example_df)
    conv = {"GAT": GATConv, "GCN": GCNConv, "SAGE": SAGEConv}[layer_type]
    assert all(isinstance(c, conv) for c in e.model.encoder.convs)
    assert np.isfinite(e.get_embeddings()[0].values).all()
    imputed = e.impute_all(na_value=NA_ENCODING)
    assert not (imputed.values == NA_ENCODING).any()
    new = e.transform(example_df[SAMPLE_COLS[:3] + ["type"]])
    assert np.isfinite(new.values).all()


def test_imputation_default_uses_sage():
    from torch_geometric.nn import SAGEConv
    make_deterministic(0)
    e = Embedder(epochs=5, na_encoding=NA_ENCODING, embedding_dimension=DIMENSION,
                 device=DEVICE, enable_imputation=True)
    e.fit(example_df)
    assert all(isinstance(c, SAGEConv) for c in e.model.encoder.convs)
