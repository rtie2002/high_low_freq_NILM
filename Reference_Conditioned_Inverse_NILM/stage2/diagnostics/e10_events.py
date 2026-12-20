"""Score fridge interruptions on observed validation events from saved predictions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from e08_report import match_events
from e07_gate import PredictionBundle


def runs(state):
    change = np.diff(np.r_[0, state.astype(np.int8), 0])
    return list(zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1) - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("prediction", nargs="+", help="name=validation_predictions.npz")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.csv)
    records = []
    bundles = {}

    for item in args.prediction:
        name, path = item.split("=", 1)
        bundle = PredictionBundle.load(Path(path))
        bundles[name] = bundle
        rows = frame.iloc[bundle.csv_timesteps].reset_index(drop=True)
        fridge = bundle.appliances.index("fridge")
        house = rows["dataset"].astype(str) + ":" + rows["house"].astype(str)
        observed = (rows["aggregate_observed"].eq(1) & rows["fridge_observed"].eq(1)).to_numpy()

        for key in house.unique():
            house_positions = np.flatnonzero(house.to_numpy() == key)
            for segment in np.unique(bundle.segment_ids[house_positions]):
                pos = house_positions[bundle.segment_ids[house_positions] == segment]
                truth = bundle.y_true_on[pos, fridge].astype(bool)
                prediction = bundle.y_pred_on[pos, fridge].astype(bool)
                valid = observed[pos]
                true_events, predicted_events = runs(truth), runs(prediction)
                matches = match_events(true_events, predicted_events)
                for event_i, (start, end) in enumerate(true_events):
                    complete = start > 0 and end + 1 < len(pos) and valid[start - 1:end + 2].all()
                    if not complete:
                        continue
                    inside = prediction[start:end + 1]
                    gaps = [(a, b) for a, b in runs(~inside) if a > 0 and b < len(inside) - 1]
                    longest_gap = max((b - a + 1 for a, b in runs(~inside)), default=0)
                    matched = matches.get(event_i)
                    if matched is None:
                        onset_delay = offset_delay = np.nan
                        iou = 0.0
                    else:
                        pred_index, iou = matched
                        pred_start, pred_end = predicted_events[pred_index]
                        onset_delay = 8 * (pred_start - start)
                        offset_delay = 8 * (pred_end - end)
                    records.append({
                        "model": name, "house": key, "segment": int(segment),
                        "csv_start": int(bundle.csv_timesteps[pos[start]]),
                        "csv_end": int(bundle.csv_timesteps[pos[end]]),
                        "duration_s": 8 * (end - start + 1),
                        "interruptions": len(gaps),
                        "fragments": len(runs(inside)),
                        "longest_missed_s": 8 * longest_gap,
                        "whole_event_missed": int(not inside.any()),
                        "onset_delay_s": onset_delay,
                        "offset_delay_s": offset_delay,
                        "event_iou": iou,
                    })

    events = pd.DataFrame(records)
    events.to_csv(args.out / "fridge_events.csv", index=False)
    summary = events.groupby(["model", "house"], as_index=False).agg(
        events=("csv_start", "size"),
        valid_hours=("duration_s", lambda v: v.sum() / 3600),
        interruptions=("interruptions", "sum"),
        fragments_per_event=("fragments", "mean"),
        longest_missed_s=("longest_missed_s", "mean"),
        whole_event_miss_rate=("whole_event_missed", "mean"),
        onset_delay_s=("onset_delay_s", "mean"),
        offset_delay_s=("offset_delay_s", "mean"),
        event_iou=("event_iou", "mean"),
    )
    summary["interruptions_per_hour"] = summary.interruptions / summary.valid_hours
    summary.to_csv(args.out / "fridge_event_summary.csv", index=False)

    for key in summary.house.unique():
        baseline = events[(events.house == key) & (events.model == "baseline")]
        if baseline.empty:
            continue
        worst = baseline.sort_values(["interruptions", "longest_missed_s"], ascending=False).iloc[0]
        first, last = int(worst.csv_start), int(worst.csv_end)
        fig, ax = plt.subplots(figsize=(12, 4))
        for name, bundle in bundles.items():
            use = (bundle.csv_timesteps >= first - 20) & (bundle.csv_timesteps <= last + 20)
            fridge = bundle.appliances.index("fridge")
            if name == "baseline":
                ax.plot(bundle.csv_timesteps[use], bundle.y_true_watts[use, fridge], color="black", label="true fridge")
            ax.plot(bundle.csv_timesteps[use], bundle.y_pred_watts[use, fridge], label=name)
        ax.set(xlabel="CSV row", ylabel="Fridge power (W)", title=f"{key} observed fridge event")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out / f"{key.replace(':', '_')}_fridge_event.png", dpi=220)
        plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
