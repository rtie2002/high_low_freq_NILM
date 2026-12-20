"""Check saved validation predictions against their reported metrics."""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import average_precision_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    evaluation = yaml.safe_load(args.config.read_text(encoding="utf-8"))["evaluation"]
    with np.load(args.run / "validation_predictions.npz", allow_pickle=False) as data:
        true = data["y_true_watts"]
        pred = data["y_pred_watts"]
        state = data["y_true_on"]
        detected = data["y_pred_on"]
        score = data["y_pred_state_prob"]
        times = data["csv_timesteps"]
        segments = data["segment_ids"]
        print(f"Points: {len(times)}, segments: {len(np.unique(segments))}")
        if len(times) != len(np.unique(times)):
            raise ValueError("Duplicate CSV timestamps in saved predictions")
        if args.reference:
            with np.load(args.reference / "validation_predictions.npz", allow_pickle=False) as ref:
                for key in ("csv_timesteps", "segment_ids", "y_true_watts", "y_true_on", "appliances"):
                    if not np.array_equal(data[key], ref[key]):
                        raise ValueError(f"Reference mismatch: {key}")
            print("Reference timestamps, labels and appliance order match.")
        assert true.shape == pred.shape == state.shape == detected.shape == score.shape
        assert np.isfinite(pred).all() and np.isfinite(score).all()
        # Match the physical nonnegative power postprocessing.
        pred = np.maximum(pred, 0)
        postprocess = evaluation.get("power_postprocess", {})
        if postprocess.get("enabled", False):
            pred[pred < postprocess.get("min_power_watts", 5)] = 0
            caps = [evaluation["max_on_power_watts"][str(a)] for a in data["appliances"]]
            pred = np.minimum(pred, caps)
        error = np.abs(pred - np.maximum(true, 0))
        on = state == 1
        tp = (on & (detected == 1)).sum(axis=0)
        fp = (~on & (detected == 1)).sum(axis=0)
        fn = (on & (detected == 0)).sum(axis=0)
        f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean()
        values = {
            "mae": float(error.mean()),
            "on_mae": float(np.mean([(error[:, i][on[:, i]]).mean()
                                    for i in range(true.shape[1]) if on[:, i].any()])),
            "average_precision": float(np.mean([
                average_precision_score(state[:, i], score[:, i])
                for i in range(true.shape[1]) if on[:, i].any()
            ])),
            "macro_f1": float(f1),
        }
    with (args.run / "validation_metrics.csv").open(newline="", encoding="utf-8-sig") as file:
        row = next(r for r in csv.DictReader(file) if r["appliance"] == "overall")
    print(f"Run: {args.run}")
    for key, value in values.items():
        reported = float(row[key])
        print(f"{key}: recomputed={value:.6f} reported={reported:.3f} difference={value-reported:+.6f}")
    print("Review differences against evaluator aggregation and postprocessing before marking P00 complete.")


if __name__ == "__main__":
    main()
