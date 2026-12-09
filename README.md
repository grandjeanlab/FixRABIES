# FixRABIES

FixRABIES prepares rodent fMRI data for ICA-FIX, supports interactive
component labelling and model training, applies FIX cleanup, and provides
dual-regression and seed-based connectivity analyses. It currently accepts
RABIES preprocessing outputs and supports the `mouseDSURQE`, `mouseAIBS`, and
`ratSIGMA` template spaces.

## Installation

For development or a local checkout, use `uv`:

```bash
git clone https://github.com/grandjeanlab/FixRABIES.git
cd FixRABIES
uv sync --dev --all-extras
uv run fixrabies -h
```

Install the optional patch-denoising dependency with:

```bash
pip install ".[patch]"
```

For a regular installation:

```bash
pip install .
```

Use the command help to see all available options and defaults:

```bash
fixrabies -h
fixrabies cleanup -h
fixrabies analyze -h
```

## Workflow

Each command uses the same working directory, passed with `-fix_dir`. For the
full ICA-FIX workflow, run commands in this order:

1. `prepare` creates one ICA-FIX-compatible scan directory per preprocessed
   scan.
2. `label` selects scans for manual component labelling and writes the
   training list.
3. `train` creates a `.pyfix_model` from the labelled scans.
4. `classify` applies that model to every prepared scan.
5. `review` opens the classification review interface.
6. `retrain` optionally creates a new model from reviewed classifications.
7. `cleanup` applies the reviewed/classified component list and optionally
   smooths and censors the denoised data.
8. `analyze` runs optional dual-regression and/or seed-based analyses on the
   cleaned, smoothed data.
9. `analyze_group` aggregates scan-level connectivity results.

Alternatively, `import` creates an analysis-ready working directory from
RABIES confound-correction outputs. Use this shorter path when FIX preparation,
labelling, training, classification, review, and cleanup are not needed:

```text
RABIES preprocessing + confound correction -> import -> analyze
```

All commands accept `-nipype` to configure execution. For example:

```bash
fixrabies prepare \
  -preprocess_dir /path/to/rabies \
  -fix_dir /path/to/fixrabies \
  -species mouseDSURQE \
  -nipype '{"plugin": "MultiProc", "n_procs": 4}'
```

## Command guide

### Prepare scans

```bash
fixrabies prepare \
  -preprocess_dir /path/to/rabies \
  -fix_dir /path/to/fixrabies \
  -species mouseDSURQE \
  -tr 1.2
```

`prepare` reads RABIES outputs, creates `data/<scan>/`, runs MELODIC, and
writes the files needed by FIX. Use `-patch_denoise '{"apply": true, ...}'`
when the optional patch-denoising dependency is installed.

Use `-FD_threshold VALUE` to remove frames whose `MeanFD` exceeds `VALUE`
before MELODIC. Preparation removes those frames from both
`filtered_func_data.nii.gz` and `fd.csv`, updates `design.fsf`, and records
the original frame index, every original FD column, and selection in
`prepare_exclude.csv`.
`-FD_threshold 0` (the default) disables frame removal.

### Label training scans

```bash
fixrabies label \
  -fix_dir /path/to/fixrabies \
  -select_label 20
```

`-select_label` is the percentage of prepared scans to label. A value of `0`
selects one scan; `100` selects all scans. The GUI writes
`hand_labels_noise.txt` in each selected scan and records absolute scan paths
in `model/training_set.txt`. If that file already has the expected number of
non-empty entries, it is reused.

### Train a model

```bash
fixrabies train \
  -fix_dir /path/to/fixrabies \
  -fix_model mouse_awake_v1 \
  -species mouseDSURQE
```

Training requires a non-empty `model/training_set.txt`; every listed scan must
be a direct child of `data/` and contain `fix/features.csv` and
`hand_labels_noise.txt`. The trained model is written as
`model/mouse_awake_v1.pyfix_model`.

`train` can also import an existing model without a training set. Pass either
the name of a model packaged with PyFIX or a path to an existing
`.pyfix_model` file:

```bash
fixrabies train \
  -fix_dir /path/to/fixrabies \
  -fix_model Standard

fixrabies train \
  -fix_dir /path/to/fixrabies \
  -fix_model /path/to/existing_model.pyfix_model
```

The model is copied to `model/<model-name>.pyfix_model`, then the command
stops without running training. Use `<model-name>` with `classify`, `review`,
and `cleanup`.

### Classify and review components

```bash
fixrabies classify \
  -fix_dir /path/to/fixrabies \
  -fix_model mouse_awake_v1 \
  -threshold 20

fixrabies review \
  -fix_dir /path/to/fixrabies \
  -fix_model mouse_awake_v1 \
  -threshold 20
```

Classification writes
`data/<scan>/fix4melview_mouse_awake_v1_thr20.txt`. Use the same model name
and threshold for `review` and `cleanup`.

### Retrain from reviewed classifications

After review, train a revised model using the reviewed classification lists:

```bash
fixrabies retrain \
  -fix_dir /path/to/fixrabies \
  -old_fix_model mouse_awake_v1 \
  -old_threshold 20 \
  -new_fix_model mouse_awake_v2 \
  -species mouseDSURQE
```

By default, retraining uses every scan in `data/`. To train from a selected
subset, provide a JSON list of direct scan directories:

```bash
fixrabies retrain \
  -fix_dir /path/to/fixrabies \
  -old_fix_model mouse_awake_v1 \
  -new_fix_model mouse_awake_v2 \
  -scan_list '[
    "/path/to/fixrabies/data/scan1",
    "/path/to/fixrabies/data/scan2"
  ]'
```

`retrain` validates the old classification output in every selected scan,
copies its reviewed component list into `hand_labels_noise.txt`, writes the
selected absolute paths to `model/training_set.txt`, and runs the normal
training workflow to create `model/mouse_awake_v2.pyfix_model`. It overwrites
the selected scans' hand-label files and the existing training-set list.

### Apply FIX cleanup

```bash
fixrabies cleanup \
  -fix_dir /path/to/fixrabies \
  -fix_model mouse_awake_v1 \
  -threshold 20 \
  -smooth 0.5 \
  -FD_threshold 0.3 \
  -DVARS_threshold 0.5
```

`cleanup` applies FIX to every classified scan, then writes
`filtered_func_data_clean_smoothed.nii.gz`. It computes DVARS, reads the
`MeanFD` column from `fd.csv`, and writes `exclude.csv` with the metrics and
their selections. Set either threshold to `0` to disable that censoring
criterion. By default, the smoothed image is masked with `mask.nii.gz` before
censoring; pass `-mask False` to disable masking.
Optional FIX flags are:

```bash
-motionhp              # add motion-parameter regression
-aggressive            # use full-variance cleanup
-highpass SECONDS      # add FIX high-pass filtering
```

### Import RABIES confound-corrected data

Use `import` to analyze RABIES confound-corrected data without running the
ICA-FIX workflow:

```bash
fixrabies import \
  -preprocess_dir /path/to/rabies_preprocessing \
  -confound_dir /path/to/rabies_confound_correction \
  -fix_dir /path/to/fixrabies_analysis \
  -species mouseDSURQE
```

`-confound_dir` must contain RABIES cleaned images below:

```text
confound_correction_datasink/cleaned_timeseries/_split_name*/*_cleaned.nii*
```

`-preprocess_dir` must contain the common-space brain mask at:

```text
bold_datasink/commonspace_mask/commonspace_template_brain_mask_resampled.nii.gz
```

For every discovered cleaned image, `import` writes an analysis-ready
`data/<scan>/` directory. It copies the cleaned image as
`filtered_func_data_clean_smoothed.nii.gz`, copies the common-space mask as
`mask.nii.gz`, and resamples the packaged species ICA template to the cleaned
image grid as `ica.nii.gz`. Continue with `fixrabies analyze`.

### Run connectivity analysis

Run dual regression with the per-scan ICA maps:

```bash
fixrabies analyze \
  -fix_dir /path/to/fixrabies \
  -dice_threshold 90 \
  -extract_threshold 15z
```

Provide `-DR_template` to resample and use a custom ICA atlas:

```bash
fixrabies analyze \
  -fix_dir /path/to/fixrabies \
  -DR_template /path/to/atlas_4d.nii.gz \
  -norm True \
  -demean True
```

`-extract_threshold` accepts a percentile such as `90p` (0--100) or a
z-score such as `7.5z`. Existing dual-regression stage-2 maps are reused, but
the outcome report is still generated.
Variance normalization and demeaning are enabled by default. Set `-norm False`
or `-demean False` to disable either option.
Scan-level outputs are written to `results/` by default; use
`-result_dir PATH` to select another directory.

Add seed-based analyses with space-separated seed mask paths, without JSON,
brackets, or commas:

```bash
fixrabies analyze \
  -fix_dir /path/to/fixrabies \
  -seed ~/templates/acc.nii.gz ./thalamus.nii.gz
```

Seed paths must point to existing files. Relative paths and `~/` are expanded
and resolved to absolute paths. Quote individual paths if they contain spaces.
Use `~/code/...`, not `~code/...`, which refers to another user's home directory.
Omitting `-seed` or supplying it without paths disables seed analysis; supplying
one or more paths enables it.

### Aggregate group analysis

Aggregate completed scan-level results after `analyze`:

```bash
fixrabies analyze_group \
  -fix_dir /path/to/fixrabies \
  -dr True \
  -seed False
```

Dual-regression aggregation is enabled by default. It requires every scan to
contain `results/<scan>/dr/dr_stage2_subject00000.nii.gz`,
`dr_stage2_subject00000_Z.nii.gz`, and `outcomes.csv`. It writes the scan
order to `results_group/dr/scan_list.txt`; component-wise concatenated beta
and Z maps; their group mean, standard deviation, one-sample t-statistic, and
p-value maps; and one `outcomes_ic<N>.csv` table per component.

Add `-seed True` to aggregate seed analysis. Every scan must then contain at
least one `.nii.gz` image and `corr.txt` under `results/<scan>/seed/`.
Component maps receive the same concatenated, mean, standard-deviation,
t-statistic, and p-value outputs under
`results_group/seed/<seed-basename>/`.
`results_group/seed/corr.csv` has one row per scan and one column per
seed-correlation matrix element.

For human-pipeline dual-regression outputs organized by subject and session,
pass `-human True` and `-dr_out` pointing to the `dr_output` directory:

```bash
fixrabies analyze_group \
  -fix_dir /path/to/fixrabies \
  -human True \
  -dr_out /path/to/dr_output
```

The command finds `sub-*/ses-*` folders and writes session-specific results to
`dr_output/group_results/ses-*/`. Each session folder contains
`included_subjects.txt` and `excluded_subjects.txt`; the latter lists detected
subjects without that session folder. Each session's registered ICA and Z maps
are aggregated component-wise under `dr/ic<N>/`. The command accepts both
`dr_stage2_<sub>_<ses>_2standard.nii.gz` /
`dr_stage2_<sub>_<ses>_Zmaps_2standard.nii.gz` and the hyphenated suffix form.
A session folder that exists
but is missing either expected NIfTI input is reported as an error. For a
session with only one subject, concatenated and mean maps are written, while
standard-deviation, t-statistic, and p-value maps contain NaNs.

## Output structure

The working directory is the contract between commands:

```text
<fix_dir>/
├── data/
│   └── <scan>/
│       ├── filtered_func_data.nii.gz
│       ├── filtered_func_data.ica/
│       ├── mask.nii.gz
│       ├── fd.csv
│       ├── fix/features.csv
│       ├── hand_labels_noise.txt
│       ├── fix4melview_<model>_thr<threshold>.txt
│       ├── filtered_func_data_clean.nii.gz
│       ├── filtered_func_data_clean_smoothed.nii.gz
│       ├── ica.nii.gz
│       └── exclude.csv
├── model/
│   ├── training_set.txt
│   └── <model>.pyfix_model
├── results/
│   └── <scan>/
│       ├── dr/
│       │   ├── dr_stage2_subject00000.nii.gz
│       │   ├── dr_stage2_subject00000_Z.nii.gz
│       │   └── outcomes.csv
│       └── seed/
│           ├── <seed>.txt
│           ├── <seed>.nii.gz
│           ├── <seed>_Z.nii.gz
│           └── corr.txt
├── results_group/
│   ├── dr/
│   │   ├── scan_list.txt
│   │   └── ic<N>/
│   │       ├── dr_stage2_ic<N>_concat.nii.gz
│   │       ├── dr_stage2_ic<N>_concatZ.nii.gz
│   │       └── outcomes_ic<N>.csv
│   └── seed/
│       ├── <seed-basename>/
│       │   └── <seed-basename>_concat.nii.gz
│       └── corr.csv
└── logs/
    ├── fixrabies.log
    └── <command>.log
```

`results/<scan>/dr/outcomes.csv` has one row per ICA component and contains
the masked Dice overlap (`beta_dice`, `z_dice`) and extracted values
(`beta_value`, `z_value`) for dual-regression beta and Z maps.
`results/<scan>/seed/corr.txt` is a tab-separated correlation matrix whose
row and column names are the seed basenames.

The full ICA-FIX workflow creates all listed `data/<scan>/` files. The
analysis-only `import` workflow creates only
`filtered_func_data_clean_smoothed.nii.gz`, `mask.nii.gz`, and `ica.nii.gz`,
which are the files required by `analyze`.

## Testing

Tests do not require private imaging datasets. Filesystem tests use temporary
placeholder files, numerical tests generate tiny synthetic images, and external
workflow execution is mocked. No tests launch a GUI or run FSL/PyFIX processing.

Run the complete suite, including checks that `melodic` and `fix` are on PATH:

```bash
uv run pytest -q
```

Run portable tests without requiring FSL/PyFIX executables on PATH:

```bash
uv run pytest -q -m "not environment"
```

Run only executable availability checks:

```bash
uv run pytest -q -m environment
```

Availability checks fail if an executable is missing; they do not verify its
version or ability to process images. Bundled `ica.nii.gz` and
`highres_pveseg.nii.gz` resources are checked for all three species using
`importlib.resources`, independently of the source checkout location.

Coverage also includes CLI help and path parsing, required scan files, training
list validation, model copying, workflow dispatch, seed-workflow selection, and
frame-censoring alignment. Useful future checks include installed-wheel template
availability, supported external-tool versions, group-image affine mismatches,
and optional end-to-end smoke tests using generated images in a configured FSL
environment.
