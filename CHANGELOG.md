# Changelog

All notable changes to `scitex-ml` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Classification reports reject mixed named and unnamed tasks and require a fold number after the first call per task.
- Saved settings retain their full precision, and rounding metrics preserves integer counts and boolean flags.
- Calendar splits convert timezone-aware timestamps to UTC before sorting and grouping them.
- Univariate feature selection keeps the original feature indices and names when a training column is entirely missing.
- Incremental label encoding keeps existing codes stable and returns integer labels as integers.
- Seizure metrics raise `LabelError` for labels outside `seizure` and `interictal_control` in either calculation.
- Sliding windows respect both validation gaps, balance by sample position and return the requested number of automatic splits.
- `TimeSeriesStratifiedSplit` documentation and plot captions now explain that chronological windows can have different class proportions.
- ROC and precision-recall plots follow the supplied probability column order for integer classes.
- Each `Classifier` call returns an independent, unfitted model, including when a scaler is supplied.
- Cross-validation reports flag non-finite scores and missing confusion matrices as incomplete.
- Reporter saves raise an error when a write fails or leaves no output.
- Summary tables and fold statistics include NumPy scalar scores such as `float32`.
- Feature importance calculations reject a different number of feature names and model inputs.
- Rerunning a fold replaces its predictions and removes superseded score files after the replacement is saved.

## [0.4.0] — 2026-12-25

### Fixed

- A class that does not occur in a fold no longer moves the names of the other classes. Before,
  `calc_conf_mat([1, 1, 2, 2, 2], ..., labels=["Wake", "NREM", "REM"])` counted the NREM rows
  under Wake and the REM rows under NREM, without an error. This reached the cross-validation
  reporter in every fold without one of the classes, and the summed matrix.
- The reporter saves the confusion matrix with the right names when text labels are given in an
  order that is not alphabetical. Before, the counts were in alphabetical order and the names in
  the given order. `calc_conf_mat()` now keeps the given order.
- `calc_pre_rec_auc()` gives the right PR AUC for integer labels that do not start at 0. Before,
  a perfect classifier with the labels 1 and 2 had 0.5, without an error.
- A class called `None`, `NA` or `null` in a prediction table is counted as a class. This needs
  `scitex-io` 0.12.0 or later, which no longer reads these words as empty cells. Before, the table
  was refused.
- `calc_clf_report()` lists a class that does not occur, with support 0. Before, it returned no
  report.

Please compute tables and values of these kinds again.

### Changed

- With names in `labels`, whole numbers in the data are positions in `labels`, starting at 0, in
  every fold alike. Other codes (for example 1, 2, 3) now raise `LabelError`, a `ValueError`;
  before, they were taken in sorted order, which changed from fold to fold. Give the name of each
  code instead: `labels={1: "Wake", 2: "NREM", 3: "REM"}`. The reporter takes this form too.
- ROC AUC and PR AUC without `labels` need every class to occur; otherwise the value is `nan`, with
  the reason under `error`.

## [0.3.2] — 2026-12-25

### Fixed

- `metrics` and `report` (CLI, MCP and Python) read the columns `y_proba_0`, `y_proba_1`, ... in
  the order of the class numbers. Before, `y_proba_10` came before `y_proba_2`, so ROC AUC and
  PR AUC were wrong, without an error, for tables with more than ten classes. Please compute such
  values again. A missing column in between is now an error.
- A prediction table with empty labels is refused with the number of rows. A class called `None`,
  `NA` or `null` is read as empty; before, this ended in an unrelated error.
- `plot_optuna_study()` finds a database given by a relative path. Before, `sqlite:///./study.db`
  was read as `/study.db`: it left an empty database there and stopped. The path of the file
  itself works too, and a file that does not exist is an error.
- `plot_optuna_study()` puts the results into a folder next to the database file, as documented.
  **Before, they went under `<script>_out/`.** For a database server they stay there, without
  the user name and password in the folder name.
- `plot_optuna_study()` saves the HTML figures when PNG files cannot be made (no Google Chrome).
  `best_trial` links to the best trial also when `sort=False`.
- `EarlyStopping.models_spaths_dict` holds the full path of the saved files. Before, a relative
  path was kept as given, although the file is under `<script>_out/`.

## [0.3.1] — 2026-12-25

### Fixed

- `scitex-ml reduce-dimensions -o pca.png` writes the figure to that path. With a relative path it
  reported this path but wrote the figure into the installed `click` package (`click/core_out/`).
- `--supervised` without `--label-col` is an error. Before, it was fitted as if all labels were the same.
- A date without a time ("2023-01-15", "2023/01/15") is read as its midnight. Before,
  `TimeSeriesCalendarSplit` and `normalize_timestamp()` refused it.
- The example on the first page of the documentation runs. It called a method that does not exist.
- The README of the time series splitters imports from `scitex_ml`; its examples were run.

### Removed

- Two READMEs, a script and stored results of the package before it was split off.

## [0.3.0] — 2026-12-25

### Changed

- `l1()` and `l2()` multiply the penalty by `lambda_l1` / `lambda_l2`. Before, the value
  was ignored. **Training that passes a lambda gives other results now.** The default is
  1.0 (it said 0.01), so calls without a lambda give the same value as before.
- `MultiTaskLoss(reduction="sum")` and `"mean"` return one scalar. Before, `reduction` was
  ignored and always gave the list of losses. Other values raise `ValueError`.

### Fixed

- The cross-validation summary curves no longer stop when no fold stored its AUC. The time series
  demonstration uses the current splitters. A test checks every import of the package's own names.
- `CrossValidationExperiment.run()` and `quick_experiment()` work again. They called
  methods of the reporter that no longer exist and always ended in `AttributeError`. The
  result has `fold_metrics`, and `CrossValidationExperiment` is offered by `scitex_ml`.
- `scitex_ml.sampling.undersample(X, y)` can be called. The subpackage had no `__init__.py`.
- `TimeSeriesCalendarSplit` reads times as text correctly: a time zone or AM/PM after a fraction
  of a second was dropped without a word ("01:15:00.5 PM" became 01:15), and a time zone
  without a fraction was refused (#47).
- `stx_conf_mat()` draws again; it called a function that figrecipe does not have. A class that
  is missing in the data, or an order of `labels` that is not the sorted one, would have put counts
  into the wrong cells; that is corrected too. `labels` may be the names of the classes 0, 1, ...
- `plot_roc_curve()` and `plot_pre_rec_curve()` work without the `scitex` package, so the ROC and
  precision-recall figures of each fold are back in the report.
- `LearningCurveLogger.print()` works when arrays are logged, as in its example.
- The first example of the README runs.
- `umap(add_super_imposed=True)` works without `hues_colors`, and a class has the same color in
  every panel. `hues_colors` takes color names too.
- `pca()` and `umap()` give the separate legend figures with `use_independent_legend=True`.
  Before, this stopped with an error or gave an empty list.
- `scitex-ml --json <command>` gives JSON, as its help says.
- The skill pages agree with the code (22 places), and list the plotting functions.
- The release job runs on every runner. Before, it stopped on all runners outside the
  university cluster, because it made its scratch folder under `/data/gpfs`. It now
  uses the folder of the job and checks the image against its known digest.

### Internal

- The documentation in the package is built from this version, without the build cache (`.doctrees`).
- Configure subprocess coverage declaratively via coverage `patch = ["subprocess"]`; `tests/conftest.py` no longer writes `.pth` files into site-packages or overwrites `COVERAGE_PROCESS_START` / `COVERAGE_FILE`.

## [0.2.0] — 2026-05-27

### Added

- **Stateless analysis CLI + MCP server.** New `scitex-ml` console script and `scitex_ml._mcp_server` FastMCP server exposing three file-in → JSON/artifact-out verbs with identical CLI↔MCP JSON: `compute-metrics` ↔ `ml_compute_metrics`, `generate-report` ↔ `ml_generate_report`, `reduce-dimensions` ↔ `ml_reduce_dimensions`. Plus `list-python-apis`, the `mcp` and `skills` command groups, and shell completion. Adds Sphinx `cli`/`mcp` pages and the `04_cli-reference` / `05_mcp-tools` skill leaves. MCP parity is scoped via `audit.mcp-tools-allowlist` (scitex-dev ≥ 0.13.0).

### Changed

- `import scitex_ml` is now lazy (PEP 562 `__getattr__`): cold-start drops from ~7.9s to ~76ms so CLI tab-completion stays fast. `[heavy]` deps remain gracefully optional via `try_import_optional`.

### Added

- Initial factor-out from `scitex.ai` (umbrella scitex-python package) into a
  standalone `scitex-ml` package. Mirrors the public API of the in-umbrella
  module 1:1; the umbrella's `scitex.ai` becomes a thin re-export bridge.
- Submodules: `activation`, `classification`, `clustering`,
  `feature_extraction`, `feature_selection`, `_gen_ai` (lazy `GenAI`),
  `loss`, `metrics`, `optim`, `plt`, `sampling`, `sk`, `sklearn`,
  `training`, `utils`.
- Public API: `ClassificationReporter`, `Classifier`, `EarlyStopping`,
  `LearningCurveLogger`, `MultiTaskLoss`, `GenAI` (lazy),
  `get_optimizer`, `set_optimizer`.
