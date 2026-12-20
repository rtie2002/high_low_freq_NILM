"""Run the original MART-NILM train and evaluation pipeline from this folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from config import load_single_config, load_yaml, merge_configs
from data.dataloader import resolve_test_scenarios
from evaluation.run_summary import print_run_cost_summary, print_val_test_comparison
from evaluation.plots import export_run_figures
from model.MARTNILM import MARTNILMAdapter
from runner import evaluate_model, train_model

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config" / "config.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "evaluate", "train_evaluate", "report"), default="train_evaluate")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--eval-splits", nargs="+")
    parser.add_argument("--conditioning", choices=("none", "reference", "id", "prototype"), default="none")
    parser.add_argument("--reference-bank", type=Path)
    parser.add_argument("--signature-bank", type=Path,
                        help="E01 frozen training-house patch bank.")
    parser.add_argument("--token-bank", type=Path, help="E02 frozen local reference tokens.")
    parser.add_argument("--online-stage1-checkpoint", type=Path,
                        help="E04: recompute tokens from Stage-1 reference waveforms during training.")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Initialize E04 from the selected E02/E03 Stage-2 checkpoint.")
    parser.add_argument("--online-control", action="store_true",
                        help="E04 control: keep the online reference encoder frozen throughout.")
    parser.add_argument("--online-freeze-epochs", type=int, default=5,
                        help="E04a/b use 5; continuations E04c/E05 use 0.")
    parser.add_argument("--online-phys-weight", type=float, default=0.0,
                        help="E04b: add 0.1 times the encoder physical-descriptor loss.")
    parser.add_argument("--online-resample-root", type=Path,
                        help="E04c: resample four independent training-house events per batch.")
    parser.add_argument("--shared-query", action="store_true",
                        help="E05: share one appliance feature and power/state head.")
    parser.add_argument("--onehot-query", action="store_true",
                        help="E05 control: use projected one-hot queries instead of reference events.")
    parser.add_argument("--e06a", action="store_true",
                        help="E06a: increase the existing ON power-loss weight by 0.25.")
    parser.add_argument("--e06b", action="store_true",
                        help="E06b: add 0.1 fridge-only false-positive state loss.")
    parser.add_argument("--e06c", action="store_true",
                        help="E06c: add zero-initialized residual temporal filters for dishwasher and washer.")
    parser.add_argument("--e08", action="store_true",
                        help="Train the power head directly. Apply the state mask after reconstruction.")
    parser.add_argument("--e09-bg-weight", type=float,
                        help="E09 paired background views; 0 is the matched supervised control.")
    parser.add_argument("--e09-cross-weight", type=float,
                        help="E09 paired concurrent-appliance views; 0 is the matched control.")
    parser.add_argument("--e09-difficulty", action="store_true",
                        help="E09-D: balance focal complete events by observed interference quartile.")
    parser.add_argument("--e10-weight", type=float,
                        help="E10 fridge ON continuity; 0 is the matched control.")
    parser.add_argument("--memory-control", choices=("reference", "learned", "random"),
                        default="reference")
    parser.add_argument("--skip-training-plots", action="store_true",
                        help="Save waveforms during final evaluation only.")
    args = parser.parse_args()
    if sum((args.e06a, args.e06b, args.e06c)) > 1:
        parser.error("E06 fixes are independent experiments; select only one")

    # Report settings are independent of datasets, normalization and model weights.
    raw_config = load_yaml(CONFIG)
    reporting = raw_config["reporting"]
    baseline_path = reporting.get("baseline_run_dir")
    baseline_dir = ROOT / baseline_path if baseline_path else None
    saved_seed = None
    if args.run_dir is not None and (args.run_dir / "run_manifest.json").is_file():
        saved_seed = json.loads((args.run_dir / "run_manifest.json").read_text(encoding="utf-8")).get("seed")
    report_seed = args.seed if args.seed is not None else saved_seed or raw_config["experiment"]["seed"]
    cached_baseline = ROOT / reporting["baseline_cache_dir"] / f"mart_nilm_seed{report_seed}"
    if all((cached_baseline / "test" / house / "metrics.csv").is_file()
           for house in ("ukdale_house2", "refit_house20")):
        baseline_dir = cached_baseline

    if args.mode == "report":
        if args.run_dir is None:
            parser.error("--mode report requires --run-dir")
        export_run_figures(args.run_dir, baseline_dir)
        return

    experiment, model_config = load_single_config(CONFIG)
    if args.eval_splits == ["validation"]:
        # The training summary and plot hooks also build loaders.
        experiment["validation_only"] = True
    if args.e08:
        model_config["architecture"]["gate_mode"] = "none"
    if args.e09_bg_weight is not None:
        model_config["training"]["background_consistency"] = {
            "enabled": True, "weight": args.e09_bg_weight,
        }
    if args.e09_cross_weight is not None:
        model_config["training"]["cross_consistency"] = {
            "enabled": True, "weight": args.e09_cross_weight,
        }
    if args.e09_difficulty:
        model_config["training"]["difficulty_sampling"] = {"enabled": True}
    if args.e10_weight is not None:
        model_config["training"]["fridge_continuity"] = {"weight": args.e10_weight}
    if args.skip_training_plots:
        model_config["training"]["plots"]["enabled"] = False
    conditioning = {"mode": args.conditioning}
    if args.conditioning in ("reference", "prototype"):
        if args.reference_bank is None:
            parser.error("--reference-bank is required for reference conditioning")
        bank = torch.load(args.reference_bank, map_location="cpu", weights_only=True)
        expected = tuple(experiment["csv"]["appliances"])
        actual = tuple(name.replace("_", "") for name in bank["appliances"])
        if actual != expected:
            raise ValueError(f"Reference order {actual} differs from Stage-2 order {expected}")
        if args.conditioning == "prototype":
            conditioning["prototypes"] = bank["prototypes"].tolist()
        else:
            conditioning["vectors"] = bank["vectors"].tolist()
    model_config["architecture"]["conditioning"] = conditioning
    if args.signature_bank is not None:
        signature_bank = torch.load(args.signature_bank, map_location="cpu", weights_only=True)
        model_config["architecture"]["signature_matching"] = {
            "enabled": True,
            "references": [[patches.tolist() for patches in scales]
                           for scales in signature_bank["references"]],
        }
    if args.token_bank is not None:
        token_bank = torch.load(args.token_bank, map_location="cpu", weights_only=True)
        token_groups = token_bank["tokens"]
        if args.memory_control != "reference":
            generator = torch.Generator().manual_seed(args.seed or experiment["seed"])
            token_groups = [torch.randn(group.shape, generator=generator) *
                            group.std(dim=0, unbiased=False).clamp_min(1e-6) + group.mean(dim=0)
                            for group in token_groups]
        model_config["architecture"]["reference_attention"] = {
            "enabled": True,
            "tokens": [tokens.tolist() for tokens in token_groups],
            "trainable_tokens": args.memory_control == "learned",
        }
        if args.online_stage1_checkpoint is not None:
            model_config["architecture"]["reference_attention"].update({
                "online_stage1_checkpoint": str(args.online_stage1_checkpoint.resolve()),
                "token_bank_path": str(args.token_bank.resolve()),
                "freeze_encoder_always": args.online_control,
                "freeze_encoder_epochs": args.online_freeze_epochs,
                "physical_weight": args.online_phys_weight,
                "resample_root": str(args.online_resample_root.resolve()) if args.online_resample_root else None,
                "resample_seed": args.seed or experiment["seed"],
            })
        if args.onehot_query:
            model_config["architecture"]["reference_attention"]["onehot_query"] = True
    if args.shared_query:
        model_config["architecture"]["shared_query_head"] = {"enabled": True}
    if args.e06a:
        model_config["loss"]["power_on_weight"] += 0.25
    if args.e06b:
        model_config["loss"]["e06b_fridge_fp_weight"] = 0.1
    if args.e06c:
        model_config["architecture"]["event_refinement"] = {"enabled": True}
    merged = merge_configs(experiment, model_config)
    data_root = args.data_path or ROOT / experiment["data_root"]
    adapter = MARTNILMAdapter(merged, data_root=str(data_root.resolve()))
    run_dir = args.run_dir or ROOT / "runs" / merged["experiment_id"] / args.conditioning
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "conditioning.json").write_text(json.dumps({
        "mode": args.conditioning,
        "reference_bank": str(args.reference_bank) if args.reference_bank else None,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
    }, indent=2), encoding="utf-8")

    if args.mode in ("train", "train_evaluate"):
        checkpoint = train_model(adapter, run_dir, epochs=args.epochs, seed=args.seed,
                                 init_checkpoint=args.init_checkpoint)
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
        export_run_figures(run_dir, baseline_dir)
        print_run_cost_summary(run_dir)


if __name__ == "__main__":
    main()
