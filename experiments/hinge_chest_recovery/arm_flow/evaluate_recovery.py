"""Arm-local Base evaluation with left P0 recovery and closed-loop OOD recheck."""
import argparse
from pathlib import Path
import sys

import yaml

from .evaluate import settings as base_settings
from ..evaluation import evaluate, evaluate_closed_loop


def settings(argv, parser):
    parser.add_argument("--recovery-config", default=str(Path(__file__).with_name("recovery.yaml")))
    parser.add_argument("--left-checkpoint", help="Override the left P0 policy checkpoint")
    parser.add_argument("--left-nll-threshold", type=float, help="Override the left OOD limit")
    parser.add_argument("--output", help="New run directory")
    parser.add_argument("--device", help="Override Base, Flow and recovery policy devices")
    parser.add_argument("--shadow", action="store_true", help=argparse.SUPPRESS)
    args, base_args = parser.parse_known_args(argv)
    if args.shadow:
        parser.error("Use arm_flow.evaluate for shadow evaluation without recovery")
    extra = yaml.safe_load(Path(args.recovery_config).expanduser().read_text())
    if not isinstance(extra, dict) or not {"recovery", "routing", "output_directory"} <= extra.keys():
        parser.error("Pass arm_flow/recovery.yaml via --recovery-config and arm_flow/eval.yaml via --config")
    base_args.extend(["--output", args.output or extra["output_directory"]])
    if args.device:
        base_args.extend(["--device", args.device])
    cfg = base_settings(base_args)
    cfg["recovery"], cfg["routing"] = extra["recovery"], extra["routing"]
    left = cfg["routing"]["policies"]["recovery_left"]
    if args.left_checkpoint:
        left["checkpoint_path"] = args.left_checkpoint
    if args.device:
        left["device"] = args.device
    inf = cfg["inference"]
    if args.left_nll_threshold is not None:
        inf["left_nll_threshold"] = args.left_nll_threshold
    if inf.get("left_nll_threshold") is None:
        inf["left_nll_threshold"] = extra.get("fallback_left_nll_threshold")
        print(f"[WARN] Using provisional left NLL limit {inf['left_nll_threshold']}. "
              "Calibrate on arm-local Base runs before comparing results.", flush=True)
    inf["stop_on_ood"] = True
    cfg["routing"]["output"] = dict(cfg["output"])
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Base options: --config (default arm_flow/eval.yaml), --episodes, --model-dir, "
               "--checkpoint, --inference-stride, --[no-]live-view, --[no-]record-video.")
    cfg = settings(sys.argv[1:] if argv is None else argv, parser)
    root = Path(cfg["geometry_flow"]["model_dir"]).expanduser()
    if not (root / "contract.json").is_file():
        parser.error(f"Missing {root / 'contract.json'}. Set --model-dir to the trained "
                     "arm_local directory used by arm_flow.evaluate.")
    evaluate.run(cfg, parser, closed_loop=evaluate_closed_loop,
                 output=cfg["output"]["directory"], save_plots=True)


if __name__ == "__main__":
    main()
