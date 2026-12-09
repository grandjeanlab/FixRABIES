from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from fixrabies.cli import build_parser
from fixrabies.nodes.analyze_group import aggregate_human_group_analysis


def _write_maps(session_dir, subject, session, value, legacy_names=False):
    session_dir.mkdir(parents=True)
    data = np.full((2, 2, 2, 2), value, dtype=np.float32)
    z_data = data * 10
    separator = "-" if legacy_names else "_"
    nib.Nifti1Image(data, np.eye(4)).to_filename(
        session_dir / f"dr_stage2_{subject}_{session}{separator}2standard.nii.gz"
    )
    nib.Nifti1Image(z_data, np.eye(4)).to_filename(
        session_dir
        / f"dr_stage2_{subject}_{session}{separator}Zmaps_2standard.nii.gz"
    )


def test_human_group_analysis_aggregates_by_session_and_lists_subjects(tmp_path):
    dr_out = tmp_path / "dr_output"
    _write_maps(dr_out / "sub-01" / "ses-01", "sub-01", "ses-01", 1)
    _write_maps(dr_out / "sub-01" / "ses-02", "sub-01", "ses-02", 2)
    _write_maps(
        dr_out / "sub-02" / "ses-01",
        "sub-02",
        "ses-01",
        3,
        legacy_names=True,
    )
    _write_maps(dr_out / "sub-03" / "ses-02", "sub-03", "ses-02", 4)
    _write_maps(dr_out / "sub-03" / "ses-03", "sub-03", "ses-03", 5)

    group_dir = Path(aggregate_human_group_analysis(dr_out))

    ses_01 = group_dir / "ses-01"
    ses_02 = group_dir / "ses-02"
    assert (ses_01 / "included_subjects.txt").read_text().splitlines() == [
        "sub-01",
        "sub-02",
    ]
    assert (ses_01 / "excluded_subjects.txt").read_text().splitlines() == [
        "sub-03"
    ]
    assert (ses_02 / "included_subjects.txt").read_text().splitlines() == [
        "sub-01",
        "sub-03",
    ]
    assert (ses_02 / "excluded_subjects.txt").read_text().splitlines() == [
        "sub-02"
    ]
    ses_03 = group_dir / "ses-03"
    assert (ses_03 / "included_subjects.txt").read_text().splitlines() == [
        "sub-03"
    ]
    assert (ses_03 / "excluded_subjects.txt").read_text().splitlines() == [
        "sub-01",
        "sub-02",
    ]

    concatenated = nib.load(
        ses_01 / "dr" / "ic1" / "dr_stage2_ic1_concat.nii.gz"
    ).get_fdata()
    mean_map = nib.load(
        ses_01 / "dr" / "ic1" / "dr_stage2_ic1_mean.nii.gz"
    ).get_fdata()
    z_map = nib.load(
        ses_02 / "dr" / "ic2" / "dr_stage2_ic2_concatZ.nii.gz"
    ).get_fdata()
    single_subject_std = nib.load(
        ses_03 / "dr" / "ic1" / "dr_stage2_ic1_std.nii.gz"
    ).get_fdata()
    assert concatenated.shape == (2, 2, 2, 2)
    assert np.all(mean_map == 2)
    assert z_map.shape == (2, 2, 2, 2)
    assert np.isnan(single_subject_std).all()


def test_human_group_analysis_reports_missing_files(tmp_path):
    session_dir = tmp_path / "dr_output" / "sub-01" / "ses-01"
    session_dir.mkdir(parents=True)

    with pytest.raises(ValueError, match="Missing human dual-regression files"):
        aggregate_human_group_analysis(session_dir.parents[1])


def test_analyze_group_parses_human_options(tmp_path):
    args = build_parser().parse_args(
        [
            "analyze_group",
            "-fix_dir",
            str(tmp_path),
            "-human",
            "True",
            "-dr_out",
            str(tmp_path / "dr_output"),
        ]
    )

    assert args.human is True
    assert args.dr_out == (tmp_path / "dr_output").resolve()
