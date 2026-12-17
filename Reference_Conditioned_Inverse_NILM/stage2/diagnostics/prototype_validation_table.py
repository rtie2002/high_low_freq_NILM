"""Recalculate UK-DALE and REFIT validation metrics from saved predictions."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load_single_config
from data.common import PredictionBundle
from evaluation.metrics import evaluate_bundle, resolve_power_postprocess
from evaluation.plots import save_paper_metrics_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--prototype", type=Path, required=True)
    parser.add_argument("--validation-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    experiment, model_config = load_single_config(
        Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    )
    datasets = pd.read_csv(args.validation_csv, usecols=["dataset"])["dataset"].astype(str)
    results = []
    for name, filename in (("MART-NILM", args.baseline),
                           ("MART + 4 prototypes", args.prototype)):
        bundle = PredictionBundle.load(filename)
        values = datasets.iloc[bundle.csv_timesteps].to_numpy()
        per_dataset = []
        for label in ("ukdale", "refit"):
            mask = values == label
            if not mask.any():
                raise ValueError(f"No {label} samples found in {filename}")
            fields = {}
            for field in ("sample_index", "y_true_watts", "y_pred_watts", "y_true_on",
                          "y_pred_on", "y_pred_state_prob", "csv_timesteps", "segment_ids"):
                data = getattr(bundle, field)
                fields[field] = (data[mask] if data is not None and len(data) == len(mask)
                                 else data)
            part = replace(bundle, **fields)
            scores = evaluate_bundle(
                part,
                sae_period=int(experiment["evaluation"].get("sae_period", 1200)),
                state_label_source="csv",
                power_postprocess=resolve_power_postprocess(experiment, part.appliances, model_config),
                sample_seconds=experiment["csv"]["sample_seconds"],
                event_tolerance_seconds=float(experiment["evaluation"].get("event_tolerance_seconds", 0)),
            )
            per_dataset.append(scores)
            scores.to_csv(args.output.parent / f"{name.replace(' ', '_')}_{label}_validation.csv", index=False)
        results.append((name, *per_dataset))
    save_paper_metrics_figure(results, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
