from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

# ==============================================================================
# Logging
# ==============================================================================


def setup_logging(command: str, fix_dir: Path, level: str):

    log_dir = fix_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.handlers.clear()

    root.setLevel(getattr(logging, level.upper()))

    formatter = logging.Formatter(
        "%(asctime)s " "[%(levelname)s] " "%(name)s: " "%(message)s"
    )

    # console output
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    # global log
    global_file = logging.FileHandler(log_dir / "fixrabies.log")
    global_file.setFormatter(formatter)
    root.addHandler(global_file)

    # command-specific log
    command_file = logging.FileHandler(log_dir / f"{command}.log")
    command_file.setFormatter(formatter)
    root.addHandler(command_file)


# ==============================================================================
# Formatter
# ==============================================================================


class FixFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawTextHelpFormatter,
):
    """Custom argparse formatter."""


class JsonDefault(dict):
    def __str__(self) -> str:
        return json.dumps(self)

    __repr__ = __str__


def parse_boolean(value: str) -> bool:
    normalized_value = value.lower()
    if normalized_value == "true":
        return True
    if normalized_value == "false":
        return False
    raise argparse.ArgumentTypeError(f"Expected True or False, got: {value}")


def absolute_path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def parse_seed_path(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError("Each seed path must be non-empty")
    try:
        return absolute_path(value)
    except (OSError, RuntimeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"Invalid seed path: {error}") from error


# ==============================================================================
# Lazy command dispatchers
# ==============================================================================


def run_prepare_command(args):
    from fixrabies.prepare import run_prepare

    run_prepare(args)


def run_label_command(args):
    from fixrabies.label import run_label

    run_label(args)


def run_train_command(args):
    from fixrabies.train import run_train

    run_train(args)


def run_retrain_command(args):
    from fixrabies.retrain import run_retrain

    run_retrain(args)


def run_classify_command(args):
    from fixrabies.classify import run_classify

    run_classify(args)


def run_review_command(args):
    from fixrabies.review import run_review

    run_review(args)


def run_cleanup_command(args):
    from fixrabies.cleanup import run_cleanup

    run_cleanup(args)


def run_analyze_command(args):
    from fixrabies.analyze import run_analyze

    run_analyze(args)


def run_analyze_group_command(args):
    from fixrabies.analyze_group import run_analyze_group

    run_analyze_group(args)


def run_import_command(args):
    from fixrabies.import_confound import run_import

    run_import(args)


# ==============================================================================
# Common arguments
# ==============================================================================


def build_common_parser():

    common = argparse.ArgumentParser(add_help=False)

    common.add_argument(
        "-fix_dir",
        type=absolute_path,
        required=True,
        metavar="PATH",
        help="""
FixRABIES working directory.

All outputs, models, logs and reports will
be saved below this directory.
""",
    )

    common.add_argument(
        "-nipype",
        type=json.loads,
        metavar="JSON",
        default={
            "plugin": "Linear",
        },
        help="""
Nipype execution settings.

Example:

-nipype '{
    "plugin": "MultiProc",
    "n_procs": 4,
    "memory_gb": 32
}'
""",
    )

    common.add_argument(
        "-log-level",
        default="INFO",
        choices=[
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        ],
        help="Logging verbosity.",
    )

    return common


# ==============================================================================
# Prepare
# ==============================================================================


def add_prepare_parser(subparsers, common):

    parser = subparsers.add_parser(
        "prepare",
        parents=[common],
        formatter_class=FixFormatter,
        help="Prepare RABIES outputs for FIX.",
        description="""
Prepare a dataset for ICA-FIX classification.

This command gathers preprocessing outputs,
extracts metadata, computes QC metrics and
creates a FixRABIES working directory.
""",
    )

    req = parser.add_argument_group("Required arguments")

    req.add_argument(
        "-species",
        default="mouseDSURQE",
        choices=[
            "mouseDSURQE",
            "mouseAIBS",
            "ratSIGMA",
        ],
        help="""
Species/template space.

mouseDSURQE
mouseAIBS
ratSIGMA
""",
    )

    req.add_argument(
        "-preprocess_dir",
        required=True,
        type=absolute_path,
        metavar="PATH",
        help="Root preprocessing directory.",
    )

    prep = parser.add_argument_group("Preprocessing options")

    prep.add_argument(
        "-preprocess_software",
        choices=["rabies"],
        default="rabies",
        help="""
Preprocessing software.

Currently only RABIES is supported.
""",
    )

    prep.add_argument(
        "-tr",
        required=True,
        type=float,
        metavar="SECONDS",
        help="""
Repetition time in seconds.
""",
    )

    prep.add_argument(
        "-FD_threshold",
        type=float,
        default=0,
        metavar="VALUE",
        help=(
            "Remove volumes with MeanFD above this threshold during "
            "preparation. Set to 0 to disable."
        ),
    )

    patch = parser.add_argument_group("Patch denoising (requires [patch])")

    patch.add_argument(
        "-patch_denoise",
        type=json.loads,
        metavar="JSON",
        default=JsonDefault(
            {
                "apply": False,
                "method": "optimal-fro",
                "patch_shape": [11, 11, 11, -1],
                "patch_overlap": [5, 5, 5, -1],
            }
        ),
        help="""
Patch denoising configuration.

Example:

-patch_denoise '{
    "apply": true,
    "method": "optimal-fro"
}'

Methods requiring a noise mask 
are not yet implemented. 

CPU execution only. 
""",
    )

    parser.set_defaults(func=run_prepare_command)


# ==============================================================================
# Label
# ==============================================================================


def add_label_parser(subparsers, common):

    parser = subparsers.add_parser(
        "label",
        parents=[common],
        formatter_class=FixFormatter,
        help="Label ICA components for training.",
    )

    label = parser.add_argument_group("Label selection")

    label.add_argument(
        "-select_label",
        type=float,
        default=20,
        metavar="PERCENT",
        help="""
Percentage of scans to include.

100 = all scans

0 = randomly choose one scan
not recommended. for testing. 

Default = 20
""",
    )

    parser.set_defaults(func=run_label_command)


# ==============================================================================
# Train
# ==============================================================================


def add_train_parser(subparsers, common):

    parser = subparsers.add_parser(
        "train",
        parents=[common],
        formatter_class=FixFormatter,
        help="Train a FIX model.",
    )

    req = parser.add_argument_group("Required arguments")

    req.add_argument(
        "-fix_model",
        required=True,
        metavar="MODEL",
        help="""
Name of model to create.

Example:

-fix_model mouse_awake_v1
""",
    )

    parser.add_argument(
        "-species",
        default="mouseDSURQE",
        choices=[
            "mouseDSURQE",
            "mouseAIBS",
            "ratSIGMA",
        ],
        help="Species/template space used to extract FIX features.",
    )

    parser.set_defaults(func=run_train_command)


# ==============================================================================
# Retrain
# ==============================================================================


def add_retrain_parser(subparsers, common):
    parser = subparsers.add_parser(
        "retrain",
        parents=[common],
        formatter_class=FixFormatter,
        help="Train a model from reviewed classifications.",
    )

    req = parser.add_argument_group("Required arguments")
    req.add_argument(
        "-old_fix_model",
        required=True,
        metavar="MODEL",
        help="Model used to create the reviewed classification files.",
    )
    req.add_argument(
        "-new_fix_model",
        required=True,
        metavar="MODEL",
        help="Name of the retrained model to create.",
    )

    options = parser.add_argument_group("Retraining options")
    options.add_argument(
        "-species",
        default="mouseDSURQE",
        choices=["mouseDSURQE", "mouseAIBS", "ratSIGMA"],
        help="Species/template space used to extract FIX features.",
    )
    options.add_argument(
        "-old_threshold",
        "-old_therhold",
        dest="old_threshold",
        type=int,
        default=20,
        metavar="VALUE",
        help="Classification threshold used with the old model.",
    )
    options.add_argument(
        "-scan_list",
        type=json.loads,
        metavar="JSON",
        help="""
Scans to use for retraining.

If omitted, all directories under <fix_dir>/data are used.
The selected absolute paths are saved to
<fix_dir>/model/training_set.txt.

Example:

-scan_list '[
    "/path/to/fixrabies/data/scan1",
    "/path/to/fixrabies/data/scan2"
]'
""",
    )

    parser.set_defaults(func=run_retrain_command)


# ==============================================================================
# Classify
# ==============================================================================


def add_classify_parser(subparsers, common):

    parser = subparsers.add_parser(
        "classify",
        parents=[common],
        formatter_class=FixFormatter,
        help="Apply a FIX classifier.",
    )

    req = parser.add_argument_group("Required arguments")

    req.add_argument(
        "-fix_model",
        required=True,
        metavar="MODEL",
        help="""
FIX model to use.

Examples:

mouseD_awake
ratS_stdrat
my_custom_model
""",
    )

    req.add_argument(
        "-threshold",
        type=int,
        default=20,
        metavar="VALUE",
        help="""
FIX threshold.

Valid range:
0 - 100
""",
    )

    parser.set_defaults(func=run_classify_command)


# ==============================================================================
# Review
# ==============================================================================


def add_review_parser(subparsers, common):

    parser = subparsers.add_parser(
        "review",
        parents=[common],
        formatter_class=FixFormatter,
        help="Generate QC reports.",
    )

    req = parser.add_argument_group("Required arguments")

    req.add_argument(
        "-fix_model",
        required=True,
        metavar="MODEL",
        help="FIX model used for classification.",
    )

    req.add_argument(
        "-threshold",
        type=int,
        default=20,
        metavar="VALUE",
        help="FIX threshold used for classification.",
    )

    parser.set_defaults(func=run_review_command)


# ==============================================================================
# Cleanup
# ==============================================================================


def add_cleanup_parser(subparsers, common):

    parser = subparsers.add_parser(
        "cleanup",
        parents=[common],
        formatter_class=FixFormatter,
        help="Apply a FIX denoising.",
    )

    req = parser.add_argument_group("Required arguments")

    req.add_argument(
        "-fix_model",
        required=True,
        metavar="MODEL",
        help="""
FIX model used for classification.
If classify hasn't been run with the model used, 
will return an error
""",
    )

    req.add_argument(
        "-threshold",
        type=int,
        default=20,
        metavar="VALUE",
        help="""
FIX threshold used for classification
If classify hasn't been run with the threshold used, 
will return an error
""",
    )

    cleanup = parser.add_argument_group("Cleanup arguments")

    cleanup.add_argument(
        "-motionhp",
        action="store_true",
        help="Apply motion-parameter regression during FIX cleanup.",
    )

    cleanup.add_argument(
        "-aggressive",
        action="store_true",
        help=(
            "Apply aggressive (full variance) cleanup instead of the "
            "default less-aggressive (unique variance) cleanup."
        ),
    )

    cleanup.add_argument(
        "-highpass",
        type=float,
        metavar="SECONDS",
        default=None,
        help="""
High-pass filtering.

omit
    no filtering

-1
    no filtering

0
    detrending only

>0
    high-pass filtering

Value corresponds to
full-width (2*sigma) in seconds.
""",
    )

    cleanup.add_argument(
        "-smooth",
        type=float,
        metavar="MM",
        default=0,
        help="""
Smoothing kernel (mm)
applied after FIX cleanup.
""",
    )

    cleanup.add_argument(
        "-mask",
        type=parse_boolean,
        metavar="BOOLEAN",
        default=True,
        help="Mask cleaned images with data/<scan>/mask.nii.gz.",
    )

    cleanup.add_argument(
        "-FD_threshold",
        type=float,
        default=0,
        metavar="VALUE",
        help="Framewise displacement threshold.",
    )

    cleanup.add_argument(
        "-DVARS_threshold",
        type=float,
        default=0,
        metavar="VALUE",
        help="DVARS threshold.",
    )

    parser.set_defaults(func=run_cleanup_command)


# ==============================================================================
# Analyze
# ==============================================================================


def add_analyze_parser(subparsers, common):

    parser = subparsers.add_parser(
        "analyze",
        parents=[common],
        formatter_class=FixFormatter,
        help="Run connectivity analyses.",
    )

    dr = parser.add_argument_group("Dual regression")

    parser.add_argument(
        "-result_dir",
        type=Path,
        default=Path("results"),
        metavar="PATH",
        help="Directory for scan-level analysis results, relative to -fix_dir.",
    )

    dr.add_argument(
        "-DR_template",
        type=absolute_path,
        metavar="/path/to/template.nii.gz",
        help="""
ICA atlas.

If omitted,
a species-specific atlas is used.
""",
    )

    dr.add_argument(
        "-norm",
        type=parse_boolean,
        metavar="BOOLEAN",
        default=True,
        help="Apply variance normalization.",
    )

    dr.add_argument(
        "-demean",
        type=parse_boolean,
        metavar="BOOLEAN",
        default=True,
        help="Demean dual-regression data and seed GLM designs.",
    )

    dr.add_argument(
        "-dice_threshold",
        type=float,
        metavar="PERCENT",
        default=90,
        help="Dice overlap threshold",
    )

    dr.add_argument(
        "-extract_threshold",
        metavar="STRING",
        default="15z",
        help="DR extraction threshold",
    )

    seed = parser.add_argument_group("Seed analysis")

    seed.add_argument(
        "-seed",
        type=parse_seed_path,
        nargs="*",
        metavar="PATH",
        default=[],
        help="""
Seed based analysis. Supply space-separated seed image paths.
Omit -seed or supply no paths to disable seed analysis.
Paths are expanded and resolved to absolute paths.

Example:

-seed ~/templates/acc.nii.gz ./thalamus.nii.gz
""",
    )

    parser.set_defaults(func=run_analyze_command)


# ==============================================================================
# Analyze group
# ==============================================================================


def add_analyze_group_parser(subparsers, common):
    parser = subparsers.add_parser(
        "analyze_group",
        parents=[common],
        formatter_class=FixFormatter,
        help="Aggregate scan-level or human session-wise connectivity analyses.",
    )
    parser.add_argument(
        "-result_dir",
        type=Path,
        default=Path("results"),
        metavar="PATH",
        help=(
            "Scan-level analysis results directory, relative to -fix_dir. "
            "Group results are written to <result_dir>_group."
        ),
    )
    parser.add_argument(
        "-human",
        type=parse_boolean,
        default=False,
        metavar="BOOLEAN",
        help="Aggregate human-pipeline dual-regression outputs by session.",
    )
    parser.add_argument(
        "-dr_out",
        type=absolute_path,
        metavar="PATH",
        help="Human pipeline dr_output directory (required with -human True).",
    )
    analysis = parser.add_argument_group("Analysis selection")
    analysis.add_argument(
        "-dr",
        type=parse_boolean,
        metavar="BOOLEAN",
        default=True,
        help="Aggregate dual-regression outputs.",
    )
    analysis.add_argument(
        "-seed",
        type=parse_boolean,
        metavar="BOOLEAN",
        default=False,
        help="Aggregate seed-analysis outputs.",
    )
    parser.set_defaults(func=run_analyze_group_command)


# ==============================================================================
# Import (rabies confound)
# ==============================================================================


def add_import_parser(subparsers, common):

    parser = subparsers.add_parser(
        "import",
        parents=[common],
        formatter_class=FixFormatter,
        help="Import RABIES confound corrected scans for analyse.",
        description="""
Import a confound-corrected dataset for analysis.

This command gathers confound corrected outputs,
and creates a minimal FixRABIES working
directory to enable the analyze command
""",
    )

    req = parser.add_argument_group("Required arguments")

    req.add_argument(
        "-species",
        default="mouseDSURQE",
        choices=[
            "mouseDSURQE",
            "mouseAIBS",
            "ratSIGMA",
        ],
        help="""
Species/template space.

mouseDSURQE
mouseAIBS
ratSIGMA
""",
    )

    req.add_argument(
        "-preprocess_dir",
        required=True,
        type=absolute_path,
        metavar="PATH",
        help="Root preprocessing directory.",
    )

    req.add_argument(
        "-confound_dir",
        required=True,
        type=absolute_path,
        metavar="PATH",
        help="Root confound_corrected directory.",
    )

    prep = parser.add_argument_group("Preprocessing options")

    prep.add_argument(
        "-preprocess_software",
        choices=["rabies"],
        default="rabies",
        help="""
Preprocessing software.

Currently only RABIES is supported.
""",
    )

    parser.set_defaults(func=run_import_command)


# ==============================================================================
# Parser builder
# ==============================================================================


def build_parser():

    common = build_common_parser()

    parser = argparse.ArgumentParser(
        prog="fixrabies",
        formatter_class=FixFormatter,
        usage="%(prog)s [-h] COMMAND ...",
        description="""
FixRABIES, a modern workflow 
to  implement FIX in rodents.
""",
        epilog="""
FIX workflows:
  prepare         Prepare RABIES outputs for FIX.
  label           Label ICA components for training.
  train           Train or import a FIX model.
  classify        Apply a FIX classifier.
  review          Review classified ICA components.
  retrain         Train a model from reviewed classifications.
  cleanup         Apply FIX denoising and post-processing.

Results workflows:
  analyze         Run scan-level connectivity analyses.

Results group workflows:
  analyze_group   Aggregate scan-level or human session-wise results.

Import workflow:
  import          Import RABIES confound-corrected data for analysis.
""",
    )

    subparsers = parser.add_subparsers(
        title="commands",
        dest="command",
        required=True,
    )
    subparsers.help = argparse.SUPPRESS

    add_prepare_parser(subparsers, common)
    add_label_parser(subparsers, common)
    add_train_parser(subparsers, common)
    add_retrain_parser(subparsers, common)
    add_classify_parser(subparsers, common)
    add_review_parser(subparsers, common)
    add_cleanup_parser(subparsers, common)
    add_analyze_parser(subparsers, common)
    add_analyze_group_parser(subparsers, common)
    add_import_parser(subparsers, common)

    return parser


# ==============================================================================
# Main entrypoint
# ==============================================================================


def main():

    parser = build_parser()
    args = parser.parse_args()

    setup_logging(
        command=args.command,
        fix_dir=args.fix_dir,
        level=args.log_level,
    )

    args.func(args)


if __name__ == "__main__":
    main()
