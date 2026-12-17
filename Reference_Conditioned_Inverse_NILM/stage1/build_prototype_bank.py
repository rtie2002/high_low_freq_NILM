"""Build four spherical K-means prototypes per appliance from a frozen Stage-1 encoder."""

import argparse
import random
from pathlib import Path

import torch
from sklearn.cluster import KMeans
from torch.nn.functional import normalize

import training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-events-per-appliance", type=int, default=2000)
    parser.add_argument("--clusters", type=int, default=4)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    manifest_hash = training.reference_manifest_hash(args.reference_root)
    if manifest_hash != checkpoint["reference_manifest_sha256"]:
        raise ValueError("Reference manifest does not match the Stage-1 checkpoint")
    if tuple(checkpoint["appliances"]) != training.APPLIANCES:
        raise ValueError("Appliance order differs from the Stage-1 checkpoint")
    train_houses = {tuple(house) for house in checkpoint["train_houses"]}
    held_out = {tuple(house) for house in checkpoint["validation_houses"] + checkpoint["test_houses"]}
    if train_houses & held_out:
        raise ValueError("Stage-1 training and held-out houses overlap")

    model = training.ApplianceReferenceEncoder(
        use_batch_norm=checkpoint["use_batch_norm"],
        temporal_pooling=checkpoint["temporal_pooling"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    events = training.load_reference_events(args.reference_root)
    rng = random.Random(checkpoint["seed"])
    prototypes, cluster_counts, event_ids = [], [], []
    for appliance_id in range(5):
        candidates = [event for event in events if event.class_id == appliance_id
                      and event.house in train_houses]
        # Draw evenly across houses so the largest house does not dominate.
        by_house = {}
        for event in candidates:
            by_house.setdefault(event.house, []).append(event)
        for house_events in by_house.values():
            rng.shuffle(house_events)
        selected = []
        while len(selected) < args.max_events_per_appliance and any(by_house.values()):
            for house in sorted(by_house):
                if by_house[house] and len(selected) < args.max_events_per_appliance:
                    selected.append(by_house[house].pop())
        if len(selected) < args.clusters:
            raise ValueError(f"Insufficient events for {training.APPLIANCES[appliance_id]}")

        dataset = training.ReferenceDataset(selected, checkpoint["normalization"])
        with torch.inference_mode():
            embeddings = torch.stack([
                normalize(model.encode(waveform), dim=0) for waveform, _ in dataset
            ])
        # Euclidean K-means on unit vectors groups by cosine similarity.
        labels = KMeans(n_clusters=args.clusters, random_state=checkpoint["seed"],
                        n_init=10).fit_predict(embeddings.numpy())
        centers = torch.stack([
            normalize(embeddings[torch.from_numpy(labels == k)].mean(0), dim=0)
            for k in range(args.clusters)
        ])
        prototypes.append(centers)
        cluster_counts.append([int((labels == k).sum()) for k in range(args.clusters)])
        event_ids.append([event.event_id for event in selected])
        print(training.APPLIANCES[appliance_id], len(selected), cluster_counts[-1], flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prototypes": torch.stack(prototypes), "appliances": training.APPLIANCES,
                "cluster_counts": cluster_counts, "event_ids": event_ids,
                "train_houses": sorted(train_houses), "manifest_sha256": manifest_hash,
                "stage1_checkpoint": str(args.checkpoint), "seed": checkpoint["seed"],
                "max_events_per_appliance": args.max_events_per_appliance,
                "clusters": args.clusters, "method": "unit_embedding_kmeans"}, args.output)
    print(f"Saved {tuple(torch.stack(prototypes).shape)} to {args.output}")


if __name__ == "__main__":
    main()
