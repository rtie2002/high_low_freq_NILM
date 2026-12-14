"""Run the complete Stage 1 -> reference bank -> Stage 2 pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml


PROJECT = Path(__file__).resolve().parent
STAGE1 = PROJECT / "stage1"
STAGE2 = PROJECT / "stage2"
REFERENCE_ROOT = PROJECT / "dataset" / "appliance_waveform reference"


def run_step(name: str, *arguments: str) -> None:
    """Run one existing project script and stop if it fails."""
    print(f"\n========== {name} ==========")
    subprocess.run([sys.executable, *arguments], cwd=PROJECT, check=True)


def default_data_path() -> Path:
    """Find the prepared five-week dataset in common local/remote layouts."""
    candidates = [
        PROJECT.parent / "multi_appliances_NILM" / "datasets" / "mixed_ukdale_refit_5w_all_house_split",
        PROJECT.parent / "martnilm" / "datasets" / "mixed_ukdale_refit_5w_all_house_split",
        Path(r"D:\Raymond\high_low_freq_NILM\multi_appliances_NILM\datasets\mixed_ukdale_refit_5w_all_house_split"),
    ]
    required_csv = Path("training") / "multi_appliance_training.csv"
    return next((path for path in candidates if (path / required_csv).is_file()), candidates[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--conditioning", choices=("reference", "none", "id"), default="reference")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--report-only", type=Path, help="Export PNGs from an existing Stage-2 run; no training.")
    args = parser.parse_args()
    if args.report_only is not None:
        run_step("Export existing results", str(STAGE2 / "main.py"),
                 "--mode", "report", "--run-dir", str(args.report_only.resolve()))
        return
    settings = yaml.safe_load((STAGE2 / "config" / "config.yaml").read_text(encoding="utf-8"))
    baseline_dir = (STAGE2 / settings["reporting"]["baseline_cache_dir"] / f"mart_nilm_seed{args.seed}").resolve()
    baseline_checkpoint = baseline_dir / "best.pt"
    baseline_splits = {
        "validation": baseline_dir / "validation_metrics.csv",
        "refit_house20": baseline_dir / "test" / "refit_house20" / "metrics.csv",
        "ukdale_house2": baseline_dir / "test" / "ukdale_house2" / "metrics.csv",
    }
    if args.conditioning == "none" and baseline_checkpoint.is_file():
        missing = [split for split, path in baseline_splits.items() if not path.is_file()]
        if missing:
            data_path = args.data_path or default_data_path()
            run_step("Complete cached baseline evaluation", str(STAGE2 / "main.py"),
                     "--mode", "evaluate", "--conditioning", "none",
                     "--checkpoint", str(baseline_checkpoint), "--run-dir", str(baseline_dir),
                     "--data-path", str(data_path), "--seed", str(args.seed), "--eval-splits", *missing)
        else:
            print(f"Reusing baseline; training skipped: {baseline_dir}", flush=True)
            run_step("Refresh baseline report", str(STAGE2 / "main.py"),
                     "--mode", "report", "--run-dir", str(baseline_dir), "--seed", str(args.seed))
        return
    if args.data_path is None:
        args.data_path = default_data_path()

    if not args.data_path.is_dir():
        raise FileNotFoundError(
            f"Dataset not found: {args.data_path}\n"
            "Pass the prepared dataset with --data-path."
        )

    # Stage 1 is required only for reference conditioning. The baseline and
    # ID control do not use a Stage-1 encoder or reference bank.
    experiment_dir = baseline_dir if args.conditioning == "none" else PROJECT / "results" / f"pipeline_{datetime.now():%Y%m%d_%H%M%S_%f}_{args.conditioning}"
    experiment_dir.mkdir(parents=True, exist_ok=args.conditioning == "none")
    stage1_dir = experiment_dir / "stage1"
    run_dir = experiment_dir if args.conditioning == "none" else experiment_dir / "stage2"
    bank = experiment_dir / "reference_bank.pt"
    print(f"Experiment folder: {experiment_dir}", flush=True)
    if args.conditioning == "reference":
        run_step("Stage 1 data check", str(STAGE1 / "training.py"), "--check-data-only")
        run_step("Stage 1 training", str(STAGE1 / "training.py"), "--run-dir", str(stage1_dir))

        checkpoint = stage1_dir / "best.pt"
        print(f"Stage 1 checkpoint: {checkpoint}")
        run_step(
            "Stage 1 validation",
            str(STAGE1 / "evaluate_embeddings.py"),
            "--checkpoint", str(checkpoint), "--split", "validation",
        )
        run_step(
            "Stage 1 test diagnostics",
            str(STAGE1 / "evaluate_embeddings.py"),
            "--checkpoint", str(checkpoint), "--split", "test",
        )
        run_step(
            "Build reference bank",
            str(STAGE1 / "build_reference_bank.py"),
            "--checkpoint", str(checkpoint),
            "--reference-root", str(REFERENCE_ROOT),
            "--output", str(bank),
        )

    train_args = [
        str(STAGE2 / "main.py"),
        "--mode", "train_evaluate",
        "--conditioning", args.conditioning,
        "--data-path", str(args.data_path),
        "--run-dir", str(run_dir),
        "--seed", str(args.seed),
        "--epochs", str(args.epochs),
        "--skip-training-plots",
        "--eval-splits", "validation",
    ]
    if args.conditioning == "reference":
        train_args += ["--reference-bank", str(bank)]
    run_step("Stage 2 training and validation", *train_args)

    checkpoint = run_dir / "best.pt"
    evaluation_args = [
        str(STAGE2 / "main.py"),
        "--mode", "evaluate",
        "--conditioning", args.conditioning,
        "--data-path", str(args.data_path),
        "--run-dir", str(run_dir),
        "--checkpoint", str(checkpoint),
        "--eval-splits", "refit_house20", "ukdale_house2",
    ]
    if args.conditioning == "reference":
        evaluation_args += ["--reference-bank", str(bank)]
    run_step("Stage 2 final evaluation", *evaluation_args)

    print(f"\nCompleted pipeline. Results: {experiment_dir}")


if __name__ == "__main__":
    main()
