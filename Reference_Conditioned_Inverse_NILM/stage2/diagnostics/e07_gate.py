"""Inspect raw and soft gated power on validation windows."""
import argparse
import json
import sys
from pathlib import Path
from types import MethodType

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load_single_config, merge_configs
from model.MARTNILM import MARTNILMAdapter


def raw_decode(self, features, off_norm=None):
    return self.power_head(features), self.state_head(features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--saved-predictions", type=Path, required=True)
    args = parser.parse_args()
    experiment, model_cfg = load_single_config(args.config)
    adapter = MARTNILMAdapter(merge_configs(experiment, model_cfg),
                             data_root=str(args.data_path.resolve()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = adapter.build_model(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    loader = adapter.build_dataloader("validation")
    with torch.no_grad():
        for head in model.backbone.appliance_heads:
            head.gate_mode = "soft"
        soft = adapter.predict_dataloader(model, loader, device, split="validation")
        for head in model.backbone.appliance_heads:
            head.decode_from_features = MethodType(raw_decode, head)
        raw = adapter.predict_dataloader(model, loader, device, split="validation")
    if not np.array_equal(raw.csv_timesteps, soft.csv_timesteps):
        raise ValueError("Prediction timestamps differ")
    with np.load(args.saved_predictions, allow_pickle=False) as saved:
        if not np.array_equal(raw.csv_timesteps, saved["csv_timesteps"]):
            raise ValueError("Saved calibration timestamps differ")
        mask = saved["y_pred_on"].copy()
        saved_power = saved["y_pred_watts"].copy()
    hard_raw = raw.y_pred_watts * mask
    hard_soft = soft.y_pred_watts * mask
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "gate_predictions.npz",
                        raw=raw.y_pred_watts, soft=soft.y_pred_watts,
                        true=raw.y_true_watts, state=raw.y_true_on,
                        score=raw.y_pred_state_prob, times=raw.csv_timesteps,
                        hard_raw=hard_raw, hard_soft=hard_soft, saved=saved_power)
    results = {}
    for i, app in enumerate(raw.appliances):
        mask = raw.y_true_on[:, i] == 1
        results[str(app)] = {}
        for name, values in (("raw", raw.y_pred_watts), ("soft", soft.y_pred_watts),
                             ("hard_raw", hard_raw), ("hard_soft", hard_soft),
                             ("saved", saved_power)):
            error = np.abs(values[:, i] - raw.y_true_watts[:, i])
            results[str(app)][name] = {
                "mae": float(error.mean()),
                "on_mae": float(error[mask].mean()) if mask.any() else None,
                "off_mae": float(error[~mask].mean()) if (~mask).any() else None,
            }
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
