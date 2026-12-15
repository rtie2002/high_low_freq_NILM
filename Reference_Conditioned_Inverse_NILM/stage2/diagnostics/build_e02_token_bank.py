"""Build frozen local reference tokens from Stage-1 training-house events."""

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage1"))
import training
from evaluate_embeddings import select_references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-resample-pool", action="store_true",
                        help="E04c: save all Stage-1 training-house events for balanced draws.")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    manifest_hash = training.reference_manifest_hash(args.reference_root)
    if manifest_hash != checkpoint["reference_manifest_sha256"]:
        raise ValueError("Stage-1 manifest does not match checkpoint")
    train_houses = {tuple(h) for h in checkpoint["train_houses"]}
    events = training.load_reference_events(args.reference_root)
    train_events = [e for e in events if e.house in train_houses]
    selected = select_references(train_events, 4, checkpoint["seed"])
    if checkpoint.get("architecture") in ("e03a", "e03b", "e03c"):
        from e03_model import E03ReferenceEncoder
        model = E03ReferenceEncoder(physical=checkpoint["architecture"] in ("e03b", "e03c"),
                                    masked=checkpoint["architecture"] == "e03c")
    else:
        model = training.ApplianceReferenceEncoder(
            use_batch_norm=checkpoint["use_batch_norm"],
            temporal_pooling=checkpoint["temporal_pooling"],
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    token_groups = []
    with torch.inference_mode():
        for group in selected:
            tokens = []
            for event in group:
                raw = torch.from_numpy(event.power_watts).float()
                power = (raw - checkpoint["normalization"]["offset"]) / checkpoint["normalization"]["scale"]
                local = (model.local_features(power) if checkpoint.get("architecture") in ("e03a", "e03b", "e03c")
                         else model.features(power[None, None]).squeeze(0))
                bins = min(len(power), 16)
                features = F.adaptive_avg_pool1d(local, bins).T
                mean = F.adaptive_avg_pool1d(raw[None, None], bins).flatten()
                peak = F.adaptive_max_pool1d(raw[None, None], bins).flatten()
                std = torch.stack([v.std(unbiased=False) for v in torch.tensor_split(raw, bins)])
                duration = torch.full((bins,), len(raw) * 8.0)
                physical = torch.stack((mean, std, peak, duration), dim=1)
                tokens.append(torch.cat((features, physical), dim=1))
            token_groups.append(torch.cat(tokens, dim=0))
    physical = torch.cat(token_groups)[:, 64:]
    center = physical.mean(0)
    scale = physical.std(0, unbiased=False).clamp_min(1.0)
    token_groups = [torch.cat((group[:, :64], (group[:, 64:] - center) / scale), dim=1)
                    for group in token_groups]
    if checkpoint.get("physical_mean") is None:
        descriptors = training.physical_targets(
            [torch.from_numpy(event.power_watts) for event in train_events],
            {"offset": 0.0, "scale": 1.0},
        )
        descriptor_mean = descriptors.mean(0)
        descriptor_std = descriptors.std(0, unbiased=False).clamp_min(1e-6)
    else:
        descriptor_mean = checkpoint["physical_mean"]
        descriptor_std = checkpoint["physical_std"]
    event_descriptors = [
        (training.physical_targets(
            [torch.from_numpy(event.power_watts) for event in group],
            {"offset": 0.0, "scale": 1.0},
        ) - descriptor_mean) / descriptor_std
        for group in selected
    ]
    pool_houses = []
    pool_power = []
    if args.include_resample_pool:
        for app in range(5):
            houses = sorted({event.house for event in train_events if event.class_id == app})
            pool_houses.append(houses)
            pool_power.append([
                [torch.from_numpy(event.power_watts.copy()) for event in train_events
                 if event.class_id == app and event.house == house]
                for house in houses
            ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tokens": token_groups, "event_ids": [[e.event_id for e in group] for group in selected],
                "event_power_watts": [[torch.from_numpy(e.power_watts).float() for e in group]
                                       for group in selected],
                "event_houses": [[e.house for e in group] for group in selected],
                "manifest_sha256": manifest_hash, "physical_mean": center,
                "physical_std": scale, "descriptor_mean": descriptor_mean,
                "descriptor_std": descriptor_std, "descriptor_targets": event_descriptors,
                "pool_houses": pool_houses, "pool_power_watts": pool_power,
                "reference_root": str(args.reference_root.resolve()),
                "stage1_checkpoint": str(args.checkpoint)}, args.output)
    print("E02 token counts:", [len(group) for group in token_groups])


if __name__ == "__main__":
    main()
