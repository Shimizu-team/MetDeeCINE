# Changelog

## 2.0.0

Release accompanying the revised version of the paper. The code was reorganised into the `metdeecine` package with a command-line interface; the Python interface of the previous version (`src/`) is not retained.

### Corrections

- **Mask construction.** When the metabolite-metabolite matrix `A` was built, a reaction participant that was not a node of the model was assigned to the last metabolite of the tables, which added spurious entries (107 non-zero entries for the example tables of the previous version). Identifiers are now matched by exact string equality and participants that are not nodes are ignored (68 entries for the same tables). The enzyme-to-metabolite mask `B` of those tables is unchanged (35 entries); enzyme identifiers are no longer truncated at the first `.` before matching.
- **Probe procedure of the CCC inference.** The single-enzyme inputs were passed to the model without the standardisation used in training, and the output for the all-zero input was not subtracted. The standardisation of training is now applied to the single-enzyme input and to the all-zero input, the output for the all-zero input is subtracted, and the difference is divided by the log change before standardisation. The mean and SD of the standardisation are saved with the model.
- **Loss and scores on measured entries.** The loss function replaced missing target values by zero in place, so that unmeasured entries entered the validation scores as zeros. Targets are no longer modified, and missing entries are excluded from the loss, from R2, PCC and MSE, and from the scores used in hyperparameter tuning.
- **Configuration of the bundled example.** The default configuration stated one layer, whereas the released weights were trained with two. `configs/uematsu2022.yaml` holds the settings with which the released weights were obtained.

### Additions

- Bootstrap training (`bootstrap` command): resampling of samples within conditions or of groups, repetition of all steps from sample pairs to CCC inference, and mean, SD and sign agreement rate of the CCCs.
- Group-wise cross-validation (for example by patient or strain), with random or user-defined fold assignment.
- Ghost-node switch (`data.ghost_nodes`): unmeasured metabolites of the reaction file can be kept as nodes without target values.
- Held-out groups (`holdout.groups`): groups are excluded from training and the fold changes between their samples are predicted by the final model.
- YAML configuration files, one per run, with validation of keys, value types and settings that would have no effect.
- Tests (`tests/`).

### Other changes

- The identifier of malate in the example tables was changed from C00711 to C00149, the identifier used in the reaction file, so that malate is linked to Fh1 and Mdh2. With the current tables, `B` has 37 and `A` 75 non-zero entries.
- `pretrained_weight.pth` was obtained with `configs/uematsu2022.yaml` from the current tables and is stored in the new format (weights, number of layers, activation, node names, standardisation statistics).
- The reaction file of the bundled example is named `reactions.txt` (previously `stoichiometry.txt`). Its content is unchanged: it lists the metabolites that take part in the reactions of each enzyme, without stoichiometric coefficients.
- Conditions and their tables are listed in the configuration instead of being collected by file name.
- Enzymes and metabolites are distinguished by the reaction file instead of by the first letter of the identifier.
- The three penalty weights are independent settings (the weight for reaction-sharing pairs was previously a multiple of the weight for the other pairs), and the hyperparameter search samples each of them log-uniformly.
- The code runs with current releases of PyTorch, NumPy and pandas.
- `environment.yml` was replaced by `requirements.txt`, and `colab_demo.ipynb` was merged into `tutorial.ipynb`.
