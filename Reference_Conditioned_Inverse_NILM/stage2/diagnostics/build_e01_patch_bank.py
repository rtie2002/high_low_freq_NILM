"""Build the fixed, training-house patch bank required by protocol E01."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage1"))
import training  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events-per-class", type=int, default=8)
    parser.add_argument("--patches-per-scale", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    events = training.load_reference_events(args.reference_root)
    train_houses = {tuple(house) for house in checkpoint["train_houses"]}
    train_events = [event for event in events if event.house in train_houses]
    rng = random.Random(args.seed)
    selected = []
    for class_id in range(5):
        # All three scales must come from the same eight complete events.
        group = [event for event in train_events
                 if event.class_id == class_id and len(event.power_watts) >= 32]
        group.sort(key=lambda event: event.event_id)
        selected.append(rng.sample(group, min(args.events_per_class, len(group))))

    references = []
    for group in selected:
        scales = []
        for length in (8, 16, 32):
            patches = []
            stride = max(1, length // 2)
            for event in group:
                power = np.asarray(event.power_watts, dtype=np.float32)
                for start in range(0, len(power) - length + 1, stride):
                    patch = power[start:start + length].copy()
                    patch -= patch.mean()
                    patch /= max(float(patch.std()), 1e-6)
                    patches.append(patch)
            rng.shuffle(patches)
            if not patches:
                raise ValueError(f"No {length}-sample patches for class {group[0].class_id}")
            scales.append(torch.from_numpy(np.stack(patches[:args.patches_per_scale])))
        references.append(scales)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "references": references,
        "appliances": training.APPLIANCES,
        "event_ids": [[event.event_id for event in group] for group in selected],
        "event_houses": [[event.house for event in group] for group in selected],
        "seed": args.seed,
        "events_per_class": args.events_per_class,
        "patches_per_scale": args.patches_per_scale,
        "scales": (8, 16, 32),
        "stage1_checkpoint": str(args.checkpoint),
        "reference_root": str(args.reference_root),
    }, args.output)
    print(f"Saved E01 patch bank to {args.output}")


if __name__ == "__main__":
    main()
