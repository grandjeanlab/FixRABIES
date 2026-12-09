from unittest.mock import patch

import pytest

from fixrabies.cli import build_parser
from fixrabies.prepare import run_prepare
from fixrabies.workflows.prepare_wf import create_prepare_fix_workflow


@pytest.mark.parametrize("mask_melodic", [False, True])
def test_prepare_mask_melodic_reaches_workflow(tmp_path, mask_melodic):
    arguments = [
        "prepare",
        "-fix_dir",
        str(tmp_path / "fix"),
        "-preprocess_dir",
        str(tmp_path / "preprocessing"),
        "-tr",
        "1.2",
    ]
    if mask_melodic:
        arguments.append("-mask_melodic")
    args = build_parser().parse_args(arguments)
    scans = {"scan": {}}

    with (
        patch("fixrabies.interfaces.prepare_rabies.prepare_rabies", return_value=scans),
        patch("fixrabies.interfaces.prepare_rabies.validate_scans") as validate,
        patch(
            "fixrabies.workflows.prepare_wf.create_prepare_fix_workflow"
        ) as create_workflow,
    ):
        run_prepare(args)

    assert args.mask_melodic is mask_melodic
    validate.assert_called_once_with(scans)
    create_workflow.assert_called_once_with(
        scans=scans,
        fix_dir=args.fix_dir,
        patch_denoise=args.patch_denoise,
        species=args.species,
        fd_threshold=args.FD_threshold,
        mask_melodic=mask_melodic,
    )
    create_workflow.return_value.run.assert_called_once_with(
        plugin="Linear", plugin_args={}
    )


@pytest.mark.parametrize("mask_melodic", [False, True])
def test_prepare_workflow_configures_melodic_mask(tmp_path, mask_melodic):
    workflow = create_prepare_fix_workflow(
        scans={},
        fix_dir=tmp_path,
        patch_denoise={"apply": False},
        species="mouseDSURQE",
        mask_melodic=mask_melodic,
    )
    melodic = workflow.get_node("melodic")
    metadata = workflow.get_node("melodic_metadata")

    assert melodic.inputs.no_mask is not mask_melodic
    assert workflow._graph.get_edge_data(metadata, melodic)["connect"] == [
        ("bg_image", "bg_image"),
        ("tr_sec", "tr_sec"),
        ("mask", "mask"),
    ]


def test_prepare_workflow_disables_masking_by_default(tmp_path):
    workflow = create_prepare_fix_workflow(
        scans={},
        fix_dir=tmp_path,
        patch_denoise={"apply": False},
        species="mouseDSURQE",
    )

    assert workflow.get_node("melodic").inputs.no_mask is True
