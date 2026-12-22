"""统一研究命令入口；各阶段可独立重跑和审计。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .config import ensure_directories, load_config
from .io import configure_logging, get_logger, read_jsonl, timed


def main():
    parser = argparse.ArgumentParser(description="Causal hidden-state final-response risk experiments")
    parser.add_argument("command", choices=["prepare", "extract", "train", "calibrate", "evaluate", "demo",
                                          "benchmark", "report", "run", "validate", "risk-audit", "length-audit",
                                          "adaptation-study"])
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--prompt")
    parser.add_argument("--violation-probability", type=float, help="Maximum violation probability for risk-audit")
    parser.add_argument("--audit-output", type=Path, help="Output JSON path for an audit or adaptation study")
    parser.add_argument("--scale-config", default="configs/scale.yaml", help="Second encoder for adaptation-study")
    parser.add_argument("--position-correction", type=Path, help="Adaptation study artifact for the streaming demo")
    args = parser.parse_args()
    if args.command != "risk-audit" and args.violation_probability is not None:
        parser.error("--violation-probability requires risk-audit")
    if args.command not in ("risk-audit", "length-audit", "adaptation-study") and args.audit_output is not None:
        parser.error("--audit-output requires risk-audit, length-audit or adaptation-study")
    if args.command != "demo" and args.position_correction is not None:
        parser.error("--position-correction requires demo")
    config = load_config(args.config)
    ensure_directories(config)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    configure_logging(config["paths"]["logs"], args.command)
    logger = get_logger("cli")
    with timed(logger, args.command, config=args.config):
        if args.command in ("prepare", "run"):
            from .data import prepare_data
            prepare_data(config)
        if args.command == "validate":
            from .extraction import validate_causal_alignment
            validate_causal_alignment(config, read_jsonl(Path(config["paths"]["processed"]) / "train.jsonl"))
        if args.command in ("extract", "run"):
            from .extraction import extract_features
            from .features import build_features
            extract_features(config)
            build_features(config)
        if args.command in ("train", "run"):
            from .engine import train_all
            train_all(config, models=args.models, seeds=args.seeds)
        if args.command in ("calibrate", "run"):
            from .engine import calibrate_all
            calibrate_all(config)
        if args.command in ("evaluate", "run"):
            from .engine import evaluate_all
            evaluate_all(config)
        if args.command == "demo":
            from .demo import run_demo
            run_demo(config, prompt=args.prompt, position_correction=args.position_correction)
        if args.command == "benchmark":
            from .demo import benchmark_generation
            benchmark_generation(config)
        if args.command == "risk-audit":
            from .risk_control import DEFAULT_VIOLATION_PROBABILITY, run_risk_audit
            delta = (args.violation_probability if args.violation_probability is not None
                     else DEFAULT_VIOLATION_PROBABILITY)
            run_risk_audit(config, models=args.models, seeds=args.seeds, violation_probability=delta,
                           output_path=args.audit_output)
        if args.command == "length-audit":
            from .length_analysis import run_length_analysis
            run_length_analysis(config, output_path=args.audit_output)
        if args.command == "adaptation-study":
            from .adaptation_experiment import run_adaptation_study
            run_adaptation_study(config, load_config(args.scale_config), output_path=args.audit_output)
        if args.command in ("report", "run"):
            from .reporting import generate_report
            generate_report(config)


if __name__ == "__main__":
    main()
