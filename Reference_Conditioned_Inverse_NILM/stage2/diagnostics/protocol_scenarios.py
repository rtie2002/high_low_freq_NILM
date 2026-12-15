"""Compare saved validation predictions by house, background and event context.

This reads existing timestamp-aligned prediction files. It never runs a model.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.common import PredictionBundle
from config import load_single_config
from evaluation.event_diagnostics import event_waveform_table
from evaluation.metrics import apply_power_postprocess_pair, resolve_power_postprocess


def sample_rows(bundle, csv, label):
    n = len(bundle.csv_timesteps)
    assert n == len(bundle.y_pred_watts) == len(bundle.y_true_on)
    rows = csv.iloc[bundle.csv_timesteps].reset_index(drop=True)
    background = np.maximum(rows["aggregate"].to_numpy() - bundle.y_true_watts.sum(axis=1), 0)
    background_bin = pd.cut(background, [0, 100, 200, 400, 800, np.inf], right=False)
    overlap = np.minimum(bundle.y_true_on.sum(axis=1), 2)
    result = []
    scenarios = {
        "all": np.full(n, "all"),
        "house": (rows["dataset"].astype(str) + ":" + rows["house"].astype(str)).to_numpy(),
        "dataset": rows["dataset"].astype(str).to_numpy(),
        "background": np.asarray(background_bin.astype(str)),
        "overlap": np.array([f"{v}+" if v == 2 else str(v) for v in overlap]),
    }
    for scenario, groups in scenarios.items():
        for group in np.unique(groups):
            mask = groups == group
            for i, appliance in enumerate(bundle.appliances):
                truth = bundle.y_true_watts[mask, i]
                prediction = bundle.y_pred_watts[mask, i]
                on = bundle.y_true_on[mask, i].astype(bool)
                predicted_on = bundle.y_pred_on[mask, i].astype(bool)
                tp = int(np.sum(on & predicted_on))
                fp = int(np.sum(~on & predicted_on))
                fn = int(np.sum(on & ~predicted_on))
                result.append({
                    "run": label, "scenario": scenario, "group": str(group),
                    "appliance": appliance, "samples": int(mask.sum()),
                    "on_samples": int(on.sum()), "off_samples": int((~on).sum()),
                    "mae_w": float(np.mean(np.abs(prediction - truth))),
                    "on_mae_w": float(np.mean(np.abs(prediction[on] - truth[on]))) if on.any() else np.nan,
                    "off_fpr": fp / int((~on).sum()) if (~on).any() else np.nan,
                    "precision": tp / (tp + fp) if tp + fp else 0.0,
                    "recall": tp / (tp + fn) if tp + fn else 0.0,
                    "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                    "ap": average_precision_score(on, bundle.y_pred_state_prob[mask, i])
                    if on.any() and (~on).any() else np.nan,
                })
    return pd.DataFrame(result), rows


def event_rows(bundle, rows, label):
    events = event_waveform_table(
        bundle, run_label=label,
        aggregate_watts=rows["aggregate"].to_numpy(),
        true_appliance_watts=bundle.y_true_watts,
        true_on=bundle.y_true_on,
        segment_ids=bundle.segment_ids, sample_seconds=8,
    )
    starts = rows.iloc[events["start_index"].to_numpy()]
    events["dataset"] = starts["dataset"].to_numpy()
    events["house"] = (starts["dataset"].astype(str) + ":" + starts["house"].astype(str)).to_numpy()
    events["length_bin"] = pd.cut(
        events["duration_samples"], [0, 16, 128, np.inf],
        labels=["1-16", "17-128", ">128"],
    ).astype(str)
    result = []
    for scenario, column in (("dataset", "dataset"), ("house", "house"),
                             ("delta_snr", "snr_bin"), ("event_length", "length_bin")):
        for (appliance, group), part in events.groupby(["appliance", column], observed=True):
            result.append({
                "run": label, "scenario": scenario, "group": str(group),
                "appliance": appliance, "events": len(part),
                "support": "sufficient" if len(part) >= 30 else "insufficient",
                "event_iou": part["event_iou"].mean(),
                "detection_rate": part["detected"].mean(),
                "event_nrmse_median": part["event_nrmse"].median(),
            })
    return pd.DataFrame(result), events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("prediction", nargs="+", help="label=validation_predictions.npz")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    csv = pd.read_csv(args.csv)
    experiment, model_config = load_single_config(Path(__file__).resolve().parents[1] / "config" / "config.yaml")
    sample_tables, event_tables, all_events = [], [], []
    reference_timestamps = None
    for item in args.prediction:
        label, filename = item.split("=", 1)
        bundle = PredictionBundle.load(Path(filename))
        postprocess = resolve_power_postprocess(experiment, bundle.appliances, model_config)
        true_power, predicted_power = apply_power_postprocess_pair(
            bundle.y_true_watts, bundle.y_pred_watts, postprocess,
        )
        bundle = replace(bundle, y_true_watts=true_power, y_pred_watts=predicted_power)
        if reference_timestamps is None:
            reference_timestamps = bundle.csv_timesteps
        else:
            assert np.array_equal(reference_timestamps, bundle.csv_timesteps), "Prediction timelines differ"
        samples, rows = sample_rows(bundle, csv, label)
        event_summary, events = event_rows(bundle, rows, label)
        sample_tables.append(samples)
        event_tables.append(event_summary)
        all_events.append(events)
    pd.concat(sample_tables).to_csv(args.out / "sample_scenarios.csv", index=False)
    pd.concat(event_tables).to_csv(args.out / "event_scenarios.csv", index=False)
    pd.concat(all_events).to_csv(args.out / "individual_events.csv", index=False)
    print(args.out)


if __name__ == "__main__":
    main()
