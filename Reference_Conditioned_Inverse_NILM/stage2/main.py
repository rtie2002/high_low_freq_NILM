"""Run the original MART-NILM train and evaluation pipeline from this folder."""

from __future__ import annotations

import argparse
from pathlib import Path

from config import load_experiment, load_model_config, merge_configs
from data.dataloader import resolve_test_scenarios
from evaluation.run_summary import print_run_cost_summary, print_val_test_comparison
from model.MARTNILM import MARTNILMAdapter
from runner import evaluate_model, train_model

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "config" / "experiment.yaml"
MODEL_CONFIG = ROOT / "config" / "models" / "mart_nilm.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "evaluate", "train_evaluate"), default="train_evaluate")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--eval-splits", nargs="+")
    args = parser.parse_args()

    experiment = load_experiment(EXPERIMENT)
    model_config = load_model_config(MODEL_CONFIG)
    merged = merge_configs(experiment, model_config)
    data_root = args.data_path or ROOT / experiment["data_root"]
    adapter = MARTNILMAdapter(merged, data_root=str(data_root.resolve()))
    run_dir = args.run_dir or ROOT / "runs" / merged["experiment_id"] / "mart_nilm"

    if args.mode in ("train", "train_evaluate"):
        checkpoint = train_model(adapter, run_dir, epochs=args.epochs, seed=args.seed)
        print(f"Saved checkpoint: {checkpoint}")

    if args.mode in ("evaluate", "train_evaluate"):
        checkpoint = args.checkpoint or run_dir / "best.pt"
        splits = args.eval_splits or ["validation", *resolve_test_scenarios(experiment)]
        for split in splits:
            print(f"Evaluating {split} from {checkpoint}")
            evaluate_model(adapter, checkpoint, run_dir, split=split, show_cost_summary=False)
        tests = [s for s in splits if s in resolve_test_scenarios(experiment)]
        if "validation" in splits and tests:
            print_val_test_comparison(run_dir, test_scenarios=tests)
        print_run_cost_summary(run_dir)


if __name__ == "__main__":
    main()
