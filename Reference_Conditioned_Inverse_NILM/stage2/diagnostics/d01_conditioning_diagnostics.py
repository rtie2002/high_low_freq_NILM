"""Run the registered D01 conditioning diagnostics without retraining."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# The script lives below ``stage2/diagnostics`` but imports the existing
# stage2 modules as top-level modules, just like ``stage2/main.py``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_single_config, load_yaml, merge_configs
from evaluation.plots import save_paper_metrics_figure
from model.MARTNILM import MARTNILMAdapter
from runner import evaluate_model


def _state_for_variant(checkpoint, variant: str, vectors: torch.Tensor):
    state = dict(checkpoint["model_state_dict"])
    key = "backbone.conditioner.vectors"
    weight_key = "backbone.conditioner.affine.weight"
    bias_key = "backbone.conditioner.affine.bias"
    if variant == "zero_affine":
        state[weight_key] = torch.zeros_like(state[weight_key])
        state[bias_key] = torch.zeros_like(state[bias_key])
    elif variant == "permuted_reference":
        state[key] = torch.roll(vectors, shifts=1, dims=0)
    elif variant == "zero_vector":
        state[key] = torch.zeros_like(vectors)
    elif variant != "reference":
        raise ValueError(variant)
    return state


def _write_checkpoint(source, state, path):
    copy = dict(source)
    copy["model_state_dict"] = state
    torch.save(copy, path)


def _bank_diagnostics(vectors: torch.Tensor):
    v = vectors.float().numpy()
    singular = np.linalg.svd(v, compute_uv=False)
    norm = np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)
    cosine = (v / norm) @ (v / norm).T
    return {
        "shape": list(v.shape),
        "rank": int(np.linalg.matrix_rank(v)),
        "singular_values": singular.tolist(),
        "condition_number_nonzero": float(singular[0] / max(singular[-1], 1e-12)),
        "pairwise_cosine": cosine.tolist(),
    }


def _affine_diagnostics(model):
    conditioner = model.backbone.conditioner
    vectors = conditioner.vectors
    with torch.no_grad():
        transformed = conditioner.affine(vectors.to(next(model.parameters()).device))
        gamma, beta = transformed.chunk(2, dim=1)
    return {
        "gamma_rms_by_appliance": gamma.float().pow(2).mean(dim=1).sqrt().cpu().tolist(),
        "beta_rms_by_appliance": beta.float().pow(2).mean(dim=1).sqrt().cpu().tolist(),
        "gamma_rms": float(gamma.float().pow(2).mean().sqrt().cpu()),
        "beta_rms": float(beta.float().pow(2).mean().sqrt().cpu()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-bank", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--splits", nargs="+", default=["validation", "refit_house20", "ukdale_house2"])
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw = load_yaml(root / "config" / "config.yaml")
    experiment, model_cfg = load_single_config(root / "config" / "config.yaml")
    bank = torch.load(args.reference_bank, map_location="cpu", weights_only=True)
    vectors = torch.as_tensor(bank["vectors"], dtype=torch.float32)
    model_cfg["architecture"]["conditioning"] = {"mode": "reference", "vectors": vectors.tolist()}
    merged = merge_configs(experiment, model_cfg)
    data_root = args.data_path or root / experiment["data_root"]
    adapter = MARTNILMAdapter(merged, data_root=str(data_root.resolve()))
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    diagnostics = {
        "checkpoint": str(args.checkpoint),
        "reference_bank": str(args.reference_bank),
        "bank": _bank_diagnostics(vectors),
        "variants": {},
    }
    for variant in ("reference", "zero_affine", "permuted_reference", "zero_vector"):
        out = args.run_dir / variant
        out.mkdir(parents=True, exist_ok=True)
        state = _state_for_variant(source, variant, vectors)
        temp_checkpoint = out / "diagnostic_checkpoint.pt"
        _write_checkpoint(source, state, temp_checkpoint)

        model = adapter.build_model(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"{variant}: checkpoint mismatch missing={missing} unexpected={unexpected}")
        diagnostics["variants"][variant] = _affine_diagnostics(model)
        diagnostics["variants"][variant]["missing_keys"] = list(missing)
        diagnostics["variants"][variant]["unexpected_keys"] = list(unexpected)

        for split in args.splits:
            print(f"D01 {variant}: evaluating {split}", flush=True)
            evaluate_model(adapter, temp_checkpoint, out, split=split, show_cost_summary=False)

        # Keep every Stage-2 result in the same paper-style layout used by the
        # MART-NILM paper: metric blocks, method rows, and UK-DALE/REFIT groups.
        # The evaluator's CSV values are reused without recomputation.
        ukdale_metrics = out / "test" / "ukdale_house2" / "metrics.csv"
        refit_metrics = out / "test" / "refit_house20" / "metrics.csv"
        if ukdale_metrics.is_file() and refit_metrics.is_file():
            save_paper_metrics_figure(
                [(variant, pd.read_csv(ukdale_metrics), pd.read_csv(refit_metrics))],
                out / "paper_metrics.png",
            )

    (args.run_dir / "d01_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )

    # One comparison figure makes the D01 ablation directly readable. Best
    # cells are bolded across variants, exactly as in a paper table.
    methods = []
    for variant in ("reference", "zero_affine", "permuted_reference", "zero_vector"):
        ukdale_metrics = args.run_dir / variant / "test" / "ukdale_house2" / "metrics.csv"
        refit_metrics = args.run_dir / variant / "test" / "refit_house20" / "metrics.csv"
        if ukdale_metrics.is_file() and refit_metrics.is_file():
            methods.append((variant, pd.read_csv(ukdale_metrics), pd.read_csv(refit_metrics)))
    if methods:
        save_paper_metrics_figure(methods, args.run_dir / "d01_paper_comparison.png")
    print(f"Saved D01 diagnostics to {args.run_dir}")


if __name__ == "__main__":
    main()
