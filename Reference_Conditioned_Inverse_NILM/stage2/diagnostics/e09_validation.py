"""Compare E09 saved validation predictions on actually observed samples."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from e07_gate import PredictionBundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("prediction", nargs="+", help="name=validation_predictions.npz")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.csv)
    records = []
    reference_times = None

    for item in args.prediction:
        name, file = item.split("=", 1)
        bundle = PredictionBundle.load(Path(file))
        if reference_times is None:
            reference_times = bundle.csv_timesteps
        else:
            np.testing.assert_array_equal(bundle.csv_timesteps, reference_times)
        rows = frame.iloc[bundle.csv_timesteps].reset_index(drop=True)
        all_observed = rows[["aggregate_observed", *[a + "_observed" for a in bundle.appliances]]].eq(1).all(axis=1).to_numpy()
        aggregate = rows["aggregate"].to_numpy()
        residual = aggregate - bundle.y_true_watts.sum(axis=1)
        house = (rows.dataset.astype(str) + ":" + rows.house.astype(str)).to_numpy()

        for house_name in np.unique(house):
            in_house = house == house_name
            for i, appliance in enumerate(bundle.appliances):
                valid = (rows.aggregate_observed.eq(1) & rows[appliance + "_observed"].eq(1)).to_numpy() & in_house
                groups = {
                    "all": valid,
                    "aggregate_lt_500": valid & (aggregate < 500),
                    "aggregate_ge_500": valid & (aggregate >= 500),
                }
                for lower, upper in zip([0, 100, 200, 400, 800], [100, 200, 400, 800, np.inf]):
                    groups[f"residual_{lower}_to_{upper}"] = (
                        all_observed & in_house & (residual >= lower) & (residual < upper)
                    )
                for group, select in groups.items():
                    if not select.any():
                        continue
                    truth = bundle.y_true_watts[select, i]
                    predicted = bundle.y_pred_watts[select, i]
                    on = bundle.y_true_on[select, i].astype(bool)
                    state = bundle.y_pred_on[select, i].astype(bool)
                    score = bundle.y_pred_state_prob[select, i]
                    error = np.abs(predicted - truth)
                    records.append({
                        "model": name, "house": house_name, "appliance": appliance,
                        "group": group, "samples": int(select.sum()),
                        "on_samples": int(on.sum()), "off_samples": int((~on).sum()),
                        "mae_w": float(error.mean()),
                        "on_mae_w": float(error[on].mean()) if on.any() else np.nan,
                        "off_mae_w": float(error[~on].mean()) if (~on).any() else np.nan,
                        "recall": float(state[on].mean()) if on.any() else np.nan,
                        "fpr": float(state[~on].mean()) if (~on).any() else np.nan,
                        "ap": float(average_precision_score(on, score)) if on.any() and (~on).any() else np.nan,
                    })

    result = pd.DataFrame(records)
    result.to_csv(args.out / "observed_scenarios.csv", index=False)
    print(result[(result.appliance == "fridge") & result.group.isin(["all", "aggregate_ge_500", "residual_800_to_inf"])].to_string(index=False))


if __name__ == "__main__":
    main()
