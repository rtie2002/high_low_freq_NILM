"""Freeze five Stage-1 event centroids for the Stage-2 comparison."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import normalize

import training
from evaluate_embeddings import select_references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    manifest_hash = training.reference_manifest_hash(args.reference_root)
    if manifest_hash != checkpoint["reference_manifest_sha256"]:
        raise ValueError("Reference manifest does not match the Stage-1 checkpoint.")
    if tuple(checkpoint["appliances"]) != training.APPLIANCES:
        raise ValueError("Stage-1 appliance order has changed.")

    train_houses = {tuple(house) for house in checkpoint["train_houses"]}
    validation_houses = {tuple(house) for house in checkpoint["validation_houses"]}
    test_houses = {tuple(house) for house in checkpoint["test_houses"]}
    if train_houses & (validation_houses | test_houses):
        raise ValueError("Stage-1 training houses overlap held-out houses.")
    events = training.load_reference_events(args.reference_root)
    train_events = [event for event in events if event.house in train_houses]
    selected = select_references(
        train_events, checkpoint["references_per_class"], checkpoint["seed"]
    )

    model = training.ApplianceReferenceEncoder(
        use_batch_norm=checkpoint["use_batch_norm"],
        temporal_pooling=checkpoint["temporal_pooling"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    vectors = []
    with torch.inference_mode():
        for class_events in selected:
            dataset = training.ReferenceDataset(class_events, checkpoint["normalization"])
            encoded = torch.stack([model.encode(waveform) for waveform, _ in dataset])
            vectors.append(normalize(normalize(encoded, dim=1).mean(dim=0), dim=0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vectors": torch.stack(vectors),  # [5, 128], Stage-1 appliance order
        "appliances": training.APPLIANCES,
        "event_ids": [[event.event_id for event in group] for group in selected],
        "event_houses": [[event.house for event in group] for group in selected],
        "stage1_checkpoint": str(args.checkpoint),
        "stage1_epoch": checkpoint["epoch"],
        "manifest_sha256": manifest_hash,
        "train_houses": sorted(train_houses),
    }
    torch.save(payload, args.output)
    print(f"Saved {tuple(payload['vectors'].shape)} reference bank to {args.output}")


if __name__ == "__main__":
    main()
