# MetDeeCINE

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shimizu-team/MetDeeCINE/blob/main/tutorial.ipynb)

MetDeeCINE (Metabolic analytical framework using Deep learning for Comprehensive Inference of multi-omics NEtwork) estimates concentration control coefficients (CCCs) from paired proteome and metabolome data. The CCC of an enzyme on a metabolite is the relative change in the steady-state concentration of the metabolite per relative change in the level of the enzyme (d ln *M* / d ln *E*).

![Overview of MetDeeCINE](MetDeeCINE.png)

## Method

1. **Fold changes.** For pairs of samples (in both directions), the log fold changes of the enzymes (input) and of the metabolites (target) are computed.
2. **Training.** A metabolism-informed graph neural network (MiGNN) learns to predict the metabolite changes from the enzyme changes.
3. **CCC inference.** The trained model is queried with inputs in which a single enzyme is changed.

MiGNN maps the enzyme log fold changes `X` to metabolite log fold changes:

```
M(0) = X (B * W_em)
M(l) = M(l-1) + f(M(l-1) W_mm),   l = 1, ..., n_layers
```

`*` is the element-wise product and `f` the activation function. `W_mm` is shared by all layers, and there are no bias terms.

The only prior knowledge is reaction connectivity: which metabolites are substrates or products (including cofactors) of the reactions catalysed by each enzyme. It enters in two places.

- `B` (enzymes x metabolites) is 1 if the metabolite takes part in a reaction of the enzyme and 0 otherwise. It masks the enzyme-to-metabolite weights `W_em`.
- `A` (metabolites x metabolites) is 1 if the two metabolites take part in the same reaction and 0 otherwise. The metabolite-to-metabolite weights `W_mm` are dense; `A` only selects their regularisation.

Stoichiometric coefficients, reaction directions, kinetic parameters and flux measurements are not used.

The loss is the mean absolute or mean squared error over the measured target entries plus three penalties: squared L2 on `B * W_em`, squared L2 on the entries of `W_mm` with `A` = 1, and L1 on the entries of `W_mm` with `A` = 0. Unmeasured targets are excluded from the loss and from every evaluation metric and are never replaced by a value.

For the CCC of enzyme *i*, the model receives, for each ordered pair of conditions, an input in which only enzyme *i* is changed, by the difference of its (log) condition means. The output for the all-zero input is subtracted and the result is divided by the change of the enzyme. The standardisation used in training is applied to both inputs, and the divisor is the change before standardisation. The CCC is the mean over the condition pairs.

## Installation

```bash
git clone https://github.com/Shimizu-team/MetDeeCINE.git
cd MetDeeCINE
conda create -n metdeecine -c conda-forge --override-channels python=3.11.4 pip
conda activate metdeecine
pip install -r requirements.txt          # package versions used in the paper
pip install .
pip install pytest notebook ipywidgets   # only for the tests and the tutorial
```

This takes a few minutes. conda only provides Python here; any other Python 3.11 installation can be used instead.

MetDeeCINE also runs with current releases of its dependencies (Python 3.10 or later): create the environment with a newer Python and leave out `pip install -r requirements.txt`; `pip install .` then installs the dependencies. Numerical results then differ slightly from those of the paper (see [Reproducibility](#reproducibility)).

## Quick start

```bash
python -m metdeecine train --config configs/uematsu2022.yaml
```

This trains MiGNN on the bundled example (about 10 seconds on one CPU thread) and writes the cross-validation scores, the final model and its CCC matrix to `results/uematsu2022/`. The example is the liver proteome and metabolome of wild-type and *ob/ob* mice in the fasting state and after oral glucose administration (15 enzymes, 27 metabolites, 47 samples; [Uematsu et al., 2022](https://doi.org/10.1016/j.isci.2022.103787)).

| Command | Purpose |
|---|---|
| `python -m metdeecine train --config FILE` | cross-validate, train the final model on all sample pairs and infer its CCC matrix |
| `python -m metdeecine bootstrap --config FILE [--replicates FIRST:STOP]` | repeat training on resampled samples and summarise the CCC matrices |
| `python -m metdeecine infer --config FILE --weights MODEL` | infer the CCC matrix from a saved model (`model.pt` of `train`) |
| `python -m metdeecine tune --config FILE` | optimise the hyperparameters with Optuna |

The same steps are available in Python:

```python
from metdeecine import Bootstrap, Config, MetDeeCINE

config = Config.from_yaml("configs/uematsu2022.yaml")
workflow = MetDeeCINE(config)
trained = workflow.train()
trained.folds   # per fold: stopping epoch, validation loss, R2, PCC, MSE
trained.ccc     # CCC matrix (enzymes x metabolites)
ensemble = Bootstrap(workflow).run("results/bootstrap")   # config.bootstrap.n_replicates replicates
ensemble.mean(), ensemble.sd(), ensemble.sign_agreement()
```

[`tutorial.ipynb`](tutorial.ipynb) walks through the input format, training and evaluation, CCC inference, bootstrap training and hyperparameter tuning on the bundled example in about two minutes. Open it with `jupyter notebook tutorial.ipynb` or on Google Colab (badge above), or execute it from the command line:

```bash
jupyter nbconvert --to notebook --execute tutorial.ipynb --output-dir results
```

## Input format

**Abundance tables** (`data.conditions`). One CSV file per condition. The first column holds the identifiers, every other column is one sample (the header is the sample name), and an empty cell is a missing value.

```
ID,sample_1,sample_2,sample_3
C00092,1.42,0.52,0.52
C00085,1.12,0.65,
14121,0.93,1.05,1.20
```

- All tables list the same identifiers in the same order. Identifiers are unique and are compared as exact strings; whitespace around an identifier is removed.
- A row is an enzyme if its identifier is an enzyme of the reaction file. Every other row is a metabolite, so the tables should hold only the enzymes of the reaction file and the metabolites.
- Enzymes without any value are dropped. Missing enzyme values are replaced by the mean of the condition, or by the mean over all samples if the condition has no value.
- Metabolites are not imputed. A metabolite without any value is not a node unless it becomes a ghost node.
- With `preprocessing.transform: log` the tables hold abundances (positive values) and natural log fold changes are formed. With `transform: none` the tables hold values that are already on a log scale and their differences are used.

**Reaction file** (`data.reactions`). One line per reaction: the enzyme, a colon, and the metabolites that take part in the reaction, separated by spaces.

```
14751:C00092 C00085 C00668 C01172 C05345
14121:C00354 C00001 C00085 C00009 C05378 C05345
```

- An enzyme may occupy several lines. A `=` between substrates and products is ignored.
- `B` uses the lines of the enzymes that are nodes of the model. `A` uses every line of the file, and a metabolite that takes part in a reaction is adjacent to itself.
- Participants that are not metabolite nodes are ignored.

**Group file** (`data.groups`, optional). A CSV file with the columns `sample` and `group` that assigns every sample (column header of the tables) to a group such as a patient or a strain. It is required for the group-wise bootstrap, for held-out groups and for group-wise cross-validation (unless a fold file lists the samples), and sample names must then be unique across tables.

**Fold file** (`cross_validation.fold_file`, optional). A CSV file with the columns `sample` and `fold`, or `group` and `fold`, that fixes the folds of a group-wise cross-validation. Folds are integers.

In the bundled example (`input/Uematsu_2022/`: four tables and `reactions.txt`), metabolites are KEGG compound IDs and enzymes are mouse gene IDs (NCBI Gene IDs, which are the entry names of KEGG GENES for *Mus musculus*). The identifier of malate in the example tables was changed from C00711 to C00149, the identifier used in the reaction file, so that malate is linked to Fh1 and Mdh2.

## Configuration reference

One YAML file describes one run; [`configs/uematsu2022.yaml`](configs/uematsu2022.yaml) is a complete example. Unknown keys, missing required keys, values of the wrong type and settings that would have no effect (for example `ghost_exclude` without ghost nodes) raise an error. A number written as text is converted (YAML reads `1e-3`, without a decimal point, as text). `data.directory`, `cross_validation.fold_file` and `output` are relative to the directory of the YAML file; the tables, the reaction file and the group file are relative to `data.directory`.

| Key | Meaning | Default |
|---|---|---|
| `data.directory` | directory of the input files | required |
| `data.conditions` | list of `{name, table}`, one per condition (at least two). The order of the list fixes the order of sample pairs, folds and condition pairs | required |
| `data.reactions` | reaction file | required |
| `data.groups` | group file | none |
| `data.ghost_nodes` | keep unmeasured metabolites of the reaction file as nodes (see [Ghost nodes](#ghost-nodes)) | `false` |
| `data.ghost_exclude` | metabolites that must not become ghost nodes (only with `ghost_nodes: true`) | `[]` |
| `preprocessing.transform` | `log` or `none` (see [Input format](#input-format)) | required |
| `preprocessing.within_condition_pairs` | also pair samples of the same condition | required |
| `preprocessing.standardization` | standardisation of the enzyme fold changes to mean 0 and SD 1: `none`; `all_pairs` (statistics of all pairs); `training_pairs` (statistics of the training pairs of each fold; the final model uses all pairs). Metabolite fold changes are not standardised | required |
| `model.n_layers` | number of layers | required |
| `model.activation` | `tanh`, `relu`, `elu`, `swish` or `mish` | required |
| `model.loss` | `mae` or `mse` | required |
| `model.lambda_enzyme_metabolite` | weight of the squared L2 penalty on `B * W_em` | required |
| `model.lambda_reaction_sharing` | weight of the squared L2 penalty on `W_mm` where `A` = 1 | required |
| `model.lambda_other_pairs` | weight of the L1 penalty on `W_mm` where `A` = 0 | required |
| `training.batch_size` | mini-batch size (training batches are shuffled and an incomplete last batch is dropped) | required |
| `training.max_epochs` | upper limit of epochs in each cross-validation fold | required |
| `training.seed` | seed of the `train` command (weight initialisation and batch order) | required |
| `training.patience` | epochs without improvement of the validation loss before training stops | `10` |
| `training.learning_rate` | learning rate of AdamW | `0.001` |
| `training.weight_decay` | weight decay of AdamW | `0.01` |
| `cross_validation.unit` | `condition`: one condition is held out per fold; pairs that involve it are the validation set and the other pairs the training set. `group`: groups are held out; pairs with both samples in the held-out fold are the validation set, pairs with both samples in other folds the training set, and pairs spanning the two are not used | required |
| `cross_validation.n_folds`, `cross_validation.seed` | number of folds and seed of the random assignment of groups to folds (`group` without `fold_file` only) | required for `group` without `fold_file` |
| `cross_validation.stratify_paired` | spread groups with samples in several conditions (for example patients with tumour and normal tissue) and the other groups evenly over the folds (`group` without `fold_file` only) | `true` |
| `cross_validation.fold_file` | fold file (`group` only) | none |
| `holdout.groups` | groups (as in the group file) that are left out of every step of training and of `tune`; `train` predicts the fold changes between the samples of these groups with the final model (`holdout_predictions.csv`). Missing enzyme values of held-out samples are replaced by the condition means of the training samples. Cannot be combined with `bootstrap` | required\* |
| `ccc.condition_pairs` | condition pairs used for CCC inference: `all` (every ordered pair) or a list of `[condition, reference]` | `all` |
| `bootstrap.n_replicates` | number of replicates | required\* |
| `bootstrap.unit` | `sample` (samples are resampled within each condition), `group` (groups are resampled) or `none` (all samples; only the seed changes) | required\* |
| `bootstrap.resample_seed` | replicate *k* resamples with seed `resample_seed + k` | required\* |
| `bootstrap.model_seed` | replicate *k* trains with seed `model_seed + k` | required\* |
| `bootstrap.vary_model_seed` | `false`: every replicate trains with `model_seed` | `true` |
| `bootstrap.condition_order` | order in which the conditions are resampled (`sample` only); it determines which random numbers each condition receives | order of `data.conditions` |
| `tuning.n_trials` | number of Optuna trials | required\* |
| `tuning.metric` | maximised score: `pcc` or `r2` (see [Hyperparameter tuning](#hyperparameter-tuning)) | required\* |
| `tuning.max_epochs` | upper limit of epochs during tuning | required\* |
| `tuning.sampler_seed` | seed of the TPE sampler | required\* |
| `tuning.search_space` | `n_layers`, `activation`, `loss` (lists of candidates) and `lambda_range` (`[low, high]`, sampled log-uniformly for each of the three penalty weights) | required\* |
| `tuning.model_seeds` | model seeds evaluated in every trial | `[training.seed]` |
| `tuning.fold_seeds` | fold-assignment seeds evaluated in every trial (`group` without `fold_file` only) | `[cross_validation.seed]` |
| `tuning.first_trial` | hyperparameters evaluated in the first trial | none |
| `runtime.threads` | number of PyTorch threads | required |
| `runtime.device` | `cpu` or `cuda` | `cpu` |
| `output` | output directory | required |

\* required if the section is present. The `bootstrap` and `tuning` sections are needed only for the corresponding commands, and the `holdout` section only to leave groups out.

## Outputs

Every command copies the configuration to `config.yaml` in the output directory.

| Command | Files |
|---|---|
| `train` | `model.pt` (weights, number of layers, activation, node names, and mean and SD of the input standardisation), `ccc.csv` (enzymes x metabolites), `cross_validation.csv` (per fold: numbers of pairs, stopping epoch, validation loss, R2, PCC, MSE), `summary.json` (seed, epochs of the final model, threads, nodes, ghost nodes); with `holdout.groups`, `holdout_predictions.csv` (measured and predicted fold changes of the pairs of held-out samples, one row per pair and measured metabolite) |
| `bootstrap` | `replicates/0000.npy` (CCC matrix) and `replicates/0000.json` (seeds, epochs, validation scores, resampled samples) for each replicate, and `replicates/settings.json` (the settings that determine the replicates); once all replicates are present, `ccc_mean.csv`, `ccc_sd.csv`, `ccc_sign_agreement.csv` and `replicates.csv` |
| `infer` | `ccc_inferred.csv` (`ccc.csv` of `train` is not overwritten) |
| `tune` | `trials.csv` (hyperparameters, R2, PCC and MSE of every trial), `best_model.yaml` (the best trial as a `model` section) |

The scores are computed on the validation pairs of each fold at the epoch with the lowest validation loss, from measured entries only: R2 is the coefficient of determination of each metabolite averaged over metabolites, PCC is the Pearson correlation across the metabolites of each sample pair averaged over pairs, and MSE is the mean squared error over all entries. The final model is trained on all pairs for floor(mean stopping epoch of the folds - `training.patience`) epochs.

`input/Uematsu_2022/pretrained_weight.pth` is the `model.pt` obtained with `configs/uematsu2022.yaml`. It is a single model; the CCCs of the experimental datasets shown in the paper are means over bootstrap replicates.

## Bootstrap

```bash
python -m metdeecine bootstrap --config configs/uematsu2022.yaml
```

Replicate *k* draws samples with replacement before the fold changes are formed. Imputation, sample pairs, standardisation, cross-validation, final training and CCC inference are then repeated on the resampled samples. A sample is never paired with a copy of itself. The summary gives, for every element of the CCC matrix, the mean, the unbiased SD and the sign agreement rate (the fraction of replicates whose CCC has the sign of the mean; empty where the mean is exactly zero). A CCC is undefined in a replicate if the condition means of the enzyme do not differ; such replicates are left out of all three statistics of the element.

The bundled configuration runs the 100 replicates used in the paper for this dataset (about 10 minutes on one CPU thread). Replicates that are already stored are skipped, so a run can be continued or split, for example `--replicates 0:50` and `--replicates 50:100`. Stored replicates are reused only if they were produced with the same settings (every key except `output`, `training.seed`, `bootstrap.n_replicates` and the `tuning` section); otherwise the command stops with an error.

## Ghost nodes

With `data.ghost_nodes: true`, the metabolites of the reaction file that have no measurement (and are not listed in `data.ghost_exclude`) are added as nodes, and the metabolite nodes are sorted by identifier. Ghost nodes enter `B` and `A`. They have no target values, so they contribute neither to the loss nor to the scores; CCCs are returned for them, and `summary.json` lists them. With `data.ghost_nodes: false`, the metabolite nodes are the measured metabolites in table order.

In the paper, ghost nodes were used for the datasets with sparse metabolite coverage (clear cell renal cell carcinoma and *E. coli* knockdown), with `ghost_exclude: [C00001, C00007, C00080]` (H2O, O2, H+).

## Hyperparameter tuning

```bash
python -m metdeecine tune --config configs/uematsu2022.yaml
```

Optuna (TPE sampler) searches the loss, the activation, the number of layers and the three penalty weights within `tuning.search_space`. Every trial is scored by the cross-validation described above, and the mean of `tuning.metric` over the folds is maximised. With several `model_seeds` or `fold_seeds`, the cross-validation is repeated for every combination and the scores are averaged.

The values in the `model` section of the bundled configuration are those adopted in the paper; they were selected in the original search. The bundled `tuning` section defines the same search (300 trials, about 25 minutes on one CPU thread). Running `tune` follows the same procedure but not the same sequence of trials, and it can select other values: in the original search the random number stream of the model continued from one trial to the next, whereas this package sets the model seed (`tuning.model_seeds`) at the start of every trial.

## Tests

```bash
python -m pytest
```

The 64 tests take about 10 seconds. They cover the construction of `B` and `A` (37 and 75 non-zero entries for the bundled example, exact matching of identifiers), the three penalty terms, the exclusion of unmeasured targets from the loss, its gradients and the scores, the CCC inference procedure, imputation and sample pairs, standardisation within folds, the number of epochs of the final model, resampling and group-wise folds, bootstrap replicates and their statistics, held-out groups, ghost nodes, the checks of the configuration, the command line, and the agreement of the released weights with their CCC matrix. One of the tests retrains the bundled example and compares the model bit by bit with the released weights; it runs only with the package versions of `requirements.txt` on Linux x86-64 and is skipped otherwise (see [Reproducibility](#reproducibility)).

## Reproducibility

- **Seeds.** All random steps are seeded from the configuration: `training.seed` (weight initialisation and batch order), `bootstrap.resample_seed` and `bootstrap.model_seed`, `cross_validation.seed` (assignment of groups to folds) and `tuning.sampler_seed`. On the same machine and with the same package versions, repeated runs on CPU give identical results.
- **Order of conditions.** The order of `data.conditions` and `bootstrap.condition_order` determines the order of sample pairs and the use of random numbers, and therefore the result.
- **Identity with the paper.** Numerical identity with the results of the paper holds with the package versions of `requirements.txt` and the number of threads given in the configuration (`runtime.threads`; 1 in the bundled configuration). In this setting, `train` reproduces `pretrained_weight.pth` exactly, and `bootstrap` reproduces exactly the 100 replicates that underlie the CCCs of the mouse dataset in the paper (verified on Linux, x86-64; other processors were not tested).
- **A single model depends on the number of threads and on the package versions.** Both change floating-point rounding, and early stopping amplifies a rounding difference when a fold stops at a different epoch.
- **Means over bootstrap replicates are stable.** For the bundled example, the 100 replicates were repeated with four threads instead of one, and with current releases instead of the pinned versions. No single replicate was reproduced exactly, but the mean CCC matrix agreed with that of the paper's setting with a Pearson correlation of 0.998.
- **GPU.** The analyses of the paper were run on CPU. With `runtime.device: cuda` the random numbers of the weight initialisation differ, so the models differ from those trained on CPU.
- Two details of the implementation serve only to keep the random number stream and the rounding identical to the code used for the analyses reported in the paper; they are marked by comments in `metdeecine/training.py` and `metdeecine/model.py`.

## Versions used in the paper

Python 3.11.4, PyTorch 2.0.1 (CPU build), NumPy 1.23.5, pandas 2.0.3, scikit-learn 1.3.0, SciPy 1.11.1, Optuna 3.3.0 and PyYAML 6.0 (`requirements.txt`), on Red Hat Enterprise Linux 9.4 (x86-64).

The tests and the tutorial were also run with Python 3.15.3, PyTorch 2.16.0, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1, Optuna 5.1.0 and PyYAML 6.0.5.

The version used in the paper is archived on Zenodo (https://doi.org/10.5281/zenodo.25371423).

## Citation

Ito T, Ohno S, Wang Y, Uematsu S, Kuroda S, Shimizu H. MetDeeCINE: Deciphering Metabolic Regulation through Deep Learning and Multi-Omics. bioRxiv (2025). https://doi.org/10.1101/2025.03.24.645125

## Licence

MIT License (see [`LICENSE`](LICENSE)).
