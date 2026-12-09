import logging
from pathlib import Path

logger = logging.getLogger("fixrabies.analyze_group")


def run_analyze_group(args):
    if getattr(args, "human", False):
        if args.dr_out is None:
            raise ValueError("-dr_out is required when -human is True")
        if not args.dr:
            raise ValueError("Human group analysis requires -dr True")
        if args.seed:
            raise ValueError("Human group analysis does not support -seed True")

        from fixrabies.nodes.analyze_group import aggregate_human_group_analysis

        logger.info("Starting human session-wise group analysis")
        aggregate_human_group_analysis(args.dr_out)
        logger.info("Finished human session-wise group analysis")
        return

    if getattr(args, "dr_out", None) is not None:
        raise ValueError("-dr_out can only be used with -human True")

    from fixrabies.interfaces.validate_inputs import (
        validate_data_directory,
        validate_group_analysis_outputs,
    )
    from fixrabies.workflows.analyze_group_wf import (
        create_analyze_group_workflow,
    )

    logger.info("Starting group analysis")
    data_dir = Path(validate_data_directory(args.fix_dir))
    scan_names = sorted(path.name for path in data_dir.iterdir() if path.is_dir())
    validate_group_analysis_outputs(
        args.fix_dir,
        args.result_dir,
        scan_names,
        args.dr,
        args.seed,
    )

    workflow = create_analyze_group_workflow(
        fix_dir=args.fix_dir,
        result_dir=args.result_dir,
        scan_names=scan_names,
        dr=args.dr,
        seed=args.seed,
    )
    nipype_args = args.nipype.copy()
    plugin = nipype_args.pop("plugin")
    workflow.run(plugin=plugin, plugin_args=nipype_args)
    logger.info("Finished group analysis")
