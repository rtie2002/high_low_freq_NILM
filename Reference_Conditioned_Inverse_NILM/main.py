"""Run the complete Stage 1 -> reference bank -> Stage 2 pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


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


def newest_stage1_checkpoint() -> Path:
    checkpoints = sorted(
        (PROJECT / "results" / "stage1").rglob("best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not checkpoints:
        raise FileNotFoundError("Stage 1 finished without creating results/stage1/**/best.pt")
    return checkpoints[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--conditioning", choices=("reference", "none", "id"), default="reference")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()
    if args.data_path is None:
        args.data_path = default_data_path()

    if not args.data_path.is_dir():
        raise FileNotFoundError(
            f"Dataset not found: {args.data_path}\n"
            "Pass the prepared dataset with --data-path."
        )

    # Stage 1 is required only for reference conditioning. The baseline and
    # ID control do not use a Stage-1 encoder or reference bank.
    bank = STAGE2 / "runs" / "fixed_reference_bank.pt"
    if args.conditioning == "reference":
        run_step("Stage 1 data check", str(STAGE1 / "training.py"), "--check-data-only")
        run_step("Stage 1 training", str(STAGE1 / "training.py"))

        checkpoint = newest_stage1_checkpoint()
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

    run_dir = STAGE2 / "runs" / f"pipeline_{datetime.now():%Y%m%d_%H%M%S}_{args.conditioning}"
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
        "--eval-splits", "validation", "refit_house20", "ukdale_house2",
    ]
    if args.conditioning == "reference":
        evaluation_args += ["--reference-bank", str(bank)]
    run_step("Stage 2 final evaluation", *evaluation_args)

    print(f"\nCompleted pipeline. Results: {run_dir}")


if __name__ == "__main__":
    main()
