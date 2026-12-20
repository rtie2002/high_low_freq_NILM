"""Score the nine fixed-weight E11-A controls. No threshold fitting or test data."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from e07_gate import (PredictionBundle, apply_power_postprocess_pair, diagnostics,
                      evaluate_bundle, load_yaml, resolve_power_postprocess,
                      save_paper_metrics_figure, waveform)

SHIFTS = [f"shift{i}" for i in range(1, 5)]


def paired_days(days, delta):
    """Resample the same UTC days for every arm. Each point gets equal weight."""
    _, index = np.unique(days, return_inverse=True)
    n = np.bincount(index)
    samples = np.random.default_rng(2026).integers(len(n), size=(2000, len(n)))
    errors = np.bincount(index, weights=delta.mean(axis=1))
    draws = errors[samples].sum(1) / n[samples].sum(1)
    return np.quantile(draws, [.025, .975])


def report(out, data):
    cfg = load_yaml(out / "config_merged.yaml")
    cal = load_yaml(out / "state_calibration.json")
    bundles = {k: PredictionBundle.load(out / (k + ".npz"))
               for k in ["native", "correct", *SHIFTS, "same", "random", "bypass"]}
    ref = bundles["correct"]
    post = resolve_power_postprocess(cfg["experiment"], ref.appliances, cfg["model"])
    csv = pd.read_csv(data / cfg["experiment"]["csv"]["validation_file"])
    rows = csv.iloc[ref.csv_timesteps]
    assert not rows.duplicated(["dataset", "house", "sequence_id", "unix_time"]).any()
    houses = rows.dataset.astype(str) + "_" + rows.house.astype(str)
    groups = {"mixed": np.ones(len(rows), dtype=bool)}
    groups.update({h: (houses == h).to_numpy() for h in sorted(houses.unique(), reverse=True)})
    tables, detail, effects = [], [], []
    fields = ("y_true_watts", "y_true_on", "y_pred_watts", "y_pred_on",
              "y_pred_state_prob", "csv_timesteps", "segment_ids")
    for house, mask in groups.items():
        frames, powers, changes = {}, {}, {}
        for label, bundle in bundles.items():
            for attr in ("csv_timesteps", "segment_ids", "y_true_on", "y_true_watts", "appliances"):
                np.testing.assert_array_equal(getattr(ref, attr), getattr(bundle, attr))
            sub = replace(bundle, **{k: getattr(bundle, k)[mask] for k in fields})
            truth, powers[label] = apply_power_postprocess_pair(sub.y_true_watts, sub.y_pred_watts, post)
            frames[label] = evaluate_bundle(sub, power_postprocess=post, state_label_source="csv",
                                            sample_seconds=8, event_tolerance_seconds=16)
            detail.extend(dict(house=house, **row) for row in diagnostics(sub, rows[mask], post, label))
            if label == "correct":
                reference = sub
        # Average the four metrics, never average predictions before scoring.
        frames["shift mean"] = pd.concat([frames[k] for k in SHIFTS]).groupby(
            "appliance", sort=False, as_index=False).mean(numeric_only=True)
        for label, frame in frames.items():
            tables.append(frame.assign(house=house, condition=label))
            arms = SHIFTS if label == "shift mean" else [label]
            changes[label] = np.mean([abs(truth - powers[k]) for k in arms], axis=0) - abs(truth - powers["correct"])
            dp = np.mean([np.abs(powers[k]-powers["correct"]).mean(0) for k in arms], axis=0)
            dq = np.mean([np.abs(bundles[k].y_pred_state_prob[mask]-reference.y_pred_state_prob).mean(0)
                          for k in arms], axis=0)
            low, high = (np.nan, np.nan) if house == "mixed" else paired_days(
                rows.unix_time.to_numpy()[mask] // 86400, changes[label])
            for i, app in enumerate(ref.appliances + ["overall"]):
                row = dict(house=house, condition=label, appliance=app, samples=int(mask.sum()),
                           D_w=dp[i] if i < 5 else dp.mean(), D_score=dq[i] if i < 5 else dq.mean())
                for metric in ("mae", "on_mae", "off_mae", "average_precision", "f1"):
                    row["delta_" + metric] = frame.iloc[i][metric] - frames["correct"].iloc[i][metric]
                if app == "overall":
                    row.update(delta_mae_low=low, delta_mae_high=high)
                effects.append(row)
        if house != "mixed":
            folder = out / house
            folder.mkdir(exist_ok=True)
            waveform(rows[mask], reference, {k: powers[k] for k in ["correct", "same", "shift1", "bypass"]},
                     cal, folder)
    metrics = pd.concat(tables, ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(detail).to_csv(out / "diagnostics.csv", index=False)
    pd.DataFrame(effects).to_csv(out / "effects.csv", index=False)
    paper = [(k, *[metrics[(metrics.house == h) & (metrics.condition == k)] for h in list(groups)[1:]])
             for k in ["native", "correct", "shift mean", "same", "random", "bypass"]]
    save_paper_metrics_figure(paper, out / "validation.png")
    print(out.name, metrics.query("house == 'mixed' and appliance == 'overall'")[
        ["condition", "mae", "on_mae", "average_precision", "f1"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    for run in args.runs:
        report(run, args.data_path)
