"""E11-P. Measure distortion sensitivity of the frozen E03a reference encoder."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage1 import training
from stage1.e03_model import E03ReferenceEncoder


def perturb(w, start, end, scale, other):
    """Watts, exclusive end. Retain OFF context and the same noise direction."""
    yield "original", 0, w
    yield "identity", 0, w.clone()
    noise = torch.randn_like(w)
    for level in range(1, 4):
        power = w.clone()
        power[start:end] *= 1 - level * .2
        yield "attenuation", level, power
        width = max(1, round((end-start) * (.05, .10, .20)[level-1]))
        left = (start + end - width) // 2
        gap = w.clone()
        gap[left:left + width] = 0
        yield "gap", level, gap
        shift = 2 ** (level-1)
        yield "shift", level, F.pad(w, (shift, 0))[:len(w)]
        yield "noise", level, (w + scale * (.01, .03, .10)[level-1] * noise).clamp_min(0)
    yield "other_class", 1, F.interpolate(other[None, None], size=len(w), mode="linear",
                                           align_corners=False).flatten()


def summarize(df):
    rng = np.random.default_rng(2026)
    for keys in [["appliance", "house", "change"], ["appliance", "change"], ["change"]]:
        for group, part in df.groupby(keys):
            meta = dict(zip(keys, group if isinstance(group, tuple) else (group,)))
            for field in ["local", "global"]:
                values = part.pivot(index="id", columns="level", values=field).to_numpy()
                n = len(values)
                row = dict(appliance="all", house="all", feature=field, events=n, support=n >= 30)
                row.update(meta)
                row.update({f"median_{i+1}": v for i, v in enumerate(np.median(values, axis=0))})
                if values.shape[1] == 3:
                    difference = values[:, 2] - values[:, 0]
                    draws = rng.choice(difference, (2000, n))
                    lower, upper = np.quantile(np.median(draws, axis=1), [.025, .975])
                    rho = spearmanr(part.level, part[field]).statistic if part[field].nunique() > 1 else np.nan
                    increasing = np.all(np.diff(np.median(values, axis=0)) > 0)
                    row.update(rho=rho, lower=lower, upper=upper, passed=bool(increasing and lower > 0))
                yield row


@torch.no_grad()
def run(out):
    start_time = time.time()
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(2026)
    path = ROOT / "results/protocol_20261215_E03a/stage1/best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["architecture"] == "e03a"
    model = E03ReferenceEncoder()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    stats = checkpoint["normalization"]
    root = training.REFERENCE_ROOT
    assert training.reference_manifest_hash(root) == checkpoint["reference_manifest_sha256"]
    houses = set(map(tuple, checkpoint["train_houses"]))
    assert houses == training.STAGE1_TRAIN_HOUSES
    events = {e.event_id: e for e in training.load_reference_events(root) if e.house in houses}
    manifest = pd.read_csv(root / "manifest.csv").set_index("event_id").loc[list(events)]
    manifest["app"] = [e.class_id for e in events.values()]
    manifest = manifest.sample(frac=1, random_state=2026)
    sample = manifest.groupby(["app", "dataset", "house"]).head(40)
    sample.to_csv(out / "sample.csv")
    records = []
    by_class = {i: g.index for i, g in sample.groupby("app")}
    for index, (event_id, row) in enumerate(sample.iterrows()):
        event = events[event_id]
        w = torch.tensor(event.power_watts, device="cuda")
        candidates = by_class[(event.class_id + 1) % 5]
        other_id = candidates[index % len(candidates)]
        other = torch.tensor(events[other_id].power_watts, device="cuda")
        a, b = int(row.off_pre_samples), len(w)-int(row.off_post_samples)
        variants = list(perturb(w, a, b, stats["scale"], other))
        x = (torch.stack([v for _, _, v in variants]) - stats["offset"]) / stats["scale"]
        # Match local_features and encode for a batch of equal-length perturbations.
        delta = torch.diff(x, dim=1, prepend=x[:, :1])
        local = model.features(torch.stack((x, delta), dim=1))
        pooled = torch.cat((local.mean(-1), local.amax(-1)), dim=1)
        dl = (local-local[:1]).abs().mean((1, 2)).cpu().numpy()
        dg = (pooled-pooled[:1]).abs().mean(1).cpu().numpy()
        assert dl[1] == dg[1] == 0
        for j, (change, level, _) in enumerate(variants):
            records.append(dict(id=event_id, other_id=other_id, house=f"{row.dataset}_{row.house}",
                                appliance=training.APPLIANCES[event.class_id], change=change,
                                length=b-a, level=level, local=dl[j], **{"global": dg[j]}))
    df = pd.DataFrame(records)
    df.to_csv(out / "distances.csv", index=False)
    summary = pd.DataFrame(summarize(df))
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.query("appliance == 'all'").to_string(index=False))
    meta = dict(checkpoint=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                seed=2026, events=len(sample), normalization=stats, device=torch.cuda.get_device_name(),
                peak_bytes=torch.cuda.max_memory_allocated(), start=start_time,
                seconds=time.time()-start_time, manifest_sha256=checkpoint["reference_manifest_sha256"])
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
