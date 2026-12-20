"""E12-0. Inventory only the original reference pool and the five training houses."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage1 import training

sys.path.insert(0, str(training.REFERENCE_ROOT))
import applainces_event_selection as rules


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def wave_hash(w):
    return hashlib.sha256(np.asarray(w, dtype="<f4").tobytes()).hexdigest()


def original_pool():
    root = training.REFERENCE_ROOT
    manifest = pd.read_csv(root / "manifest.csv").set_index("event_id")
    for app in rules.OFF_CONTEXT_SAMPLES:
        file = root / app / "events.csv"
        digest = sha(file)
        samples = pd.read_csv(file, usecols=["unix_time", "appliance_power_w"])
        times = samples.unix_time.to_numpy()
        power = samples.appliance_power_w.to_numpy()
        for e in manifest[manifest.index.str.contains("_"+app+"_")].itertuples():
            if (e.dataset, e.house) not in training.STAGE1_TRAIN_HOUSES:
                continue
            assert int(e.channel[1:]) in rules.REFERENCE_CHANNELS[e.dataset][app][e.house]
            a, b = e.sample_start_row, e.sample_end_row+1
            assert np.all(np.diff(times[a:b]) == 8) and not e.duration_censored
            yield dict(dataset=e.dataset, house=e.house, appliance=app, channel=e.channel,
                       event_id=e.Index, split="stage1_train", file=str(file), sha256=digest,
                       sequence_id="event_"+e.Index, context_start=times[a], context_end=times[b-1]+8,
                       on_start=times[a+e.off_pre_samples], on_end=times[b-e.off_post_samples-1]+8,
                       duration_sec=e.duration_sec, mean_w=e.mean_on_power_w, peak_w=e.peak_power_w,
                       waveform_sha256=wave_hash(power[a:b]), observed_fraction=np.nan)


def added_pool(data, file, digest, maps):
    for (dataset, house, seq), group in data.groupby(["dataset", "house", "sequence_id"]):
        t = group.unix_time.to_numpy()
        assert np.all(np.diff(t) == 8)
        agg = group["aggregate"].to_numpy()
        for app, context in rules.OFF_CONTEXT_SAMPLES.items():
            channel = maps[dataset][app]["channel_map"][house]
            p = group[app+"_power"].to_numpy()
            observed = group[app+"_observed"].eq(1).to_numpy()
            _, events = rules.find_on_events(p, t, app)
            rule = rules.EVENT_RULES[app]
            above = p >= rule["threshold_w"]
            blocked = above | ~np.isfinite(p)
            for i, j in events:
                pre, post = rules.available_off_context(blocked, i, j, *context, t)
                minimum = {"fridge": 8, "dishwasher": 16}.get(app, 1)
                a, b = i-pre, j+1+post
                s = slice(i, j+1)
                reason = "eligible"
                if pre < minimum or post < minimum or not (observed[a:i].any() and observed[j+1:b].any()):
                    reason = "missing_off_context"
                elif not observed[s].any() or not np.isfinite(p[a:b]).all():
                    reason = "missing_on"
                elif app in ("washingmachine", "dishwasher") and rules.has_ambiguous_idle_gap(
                        p[s], above[s], rule["min_on_sec"]):
                    reason = "ambiguous_cycle"
                elif dataset == "refit":
                    args = p[s], agg[s], t[s], t[s]+8
                    if rules.longest_severe_mismatch(*args) >= rules.MIN_SEVERE_DURATION_SEC:
                        reason = "sustained_mismatch"
                    elif app in ("microwave", "kettle") and rules.severe_active_fraction(
                            *args, rule["threshold_w"]) >= rules.SHORT_APPLIANCE_MAX_BAD_FRACTION:
                        reason = "short_mismatch"
                yield dict(dataset=dataset, house=house, appliance=app,
                           channel=("A" if dataset == "refit" else "C")+str(channel),
                           event_id=f"{dataset}_{app}_h{house:02d}_{seq}_{t[i]}",
                           sequence_id=seq, split="stage2_train", file=str(file), sha256=digest,
                           on_start=t[i], on_end=t[j]+8, context_start=t[a], context_end=t[b-1]+8,
                           duration_sec=(j+1-i)*8, mean_w=p[s].mean(), peak_w=p[s].max(),
                           observed_fraction=observed[a:b].mean(), waveform_sha256=wave_hash(p[a:b]),
                           reason=reason)


def run(data_path, out):
    out.mkdir(parents=True, exist_ok=False)
    file = data_path / "training/multi_appliance_training.csv"
    data = pd.read_csv(file)
    metadata = ROOT.parent / "martnilm/datasets" / data_path.name / "selection_summary.csv"
    selection = pd.read_csv(metadata)
    selected = selection[selection.role == "train"]
    sources = set(zip(data.dataset, data.house))
    assert sources == set(zip(selected.dataset, selected.house)) == {
        ("ukdale", 1), ("refit", 3), ("refit", 5), ("refit", 9), ("refit", 11)}
    excluded = training.STAGE1_VALIDATION_HOUSES | training.STAGE1_TEST_HOUSES | training.MART_RESERVED_HOUSES
    assert not (sources | training.STAGE1_TRAIN_HOUSES) & excluded
    assert not sources & training.STAGE1_TRAIN_HOUSES
    assert not data.duplicated(["dataset", "house", "unix_time"]).any()
    for row in selected.itertuples():
        part = data[(data.dataset == row.dataset) & (data.house == row.house)]
        assert len(part) == row.n_rows and part.unix_time.between(
            pd.Timestamp(row.start).timestamp(), pd.Timestamp(row.end).timestamp()).all()
    maps = {}
    for dataset in ["refit", "ukdale"]:
        path = ROOT.parent / "config/preprocess" / (dataset+".yaml")
        maps[dataset] = yaml.safe_load(path.read_text(encoding="utf-8"))["appliances"]
    for dataset, house in sources:
        assert len({maps[dataset][a]["channel_map"][house] for a in rules.OFF_CONTEXT_SAMPLES}) == 5

    old = pd.DataFrame(original_pool())
    assert len(old) == 65184
    old.to_csv(out / "original.csv", index=False)
    digest = sha(file)
    new = pd.DataFrame(added_pool(data, file, digest, maps))
    eligible = new[new.reason == "eligible"]
    collisions = eligible[eligible.waveform_sha256.isin(old.waveform_sha256) |
                          eligible.waveform_sha256.duplicated(keep=False)]
    collisions.to_csv(out / "hash_matches.csv", index=False)
    # Equal short quantized signals at different times need not be copies.
    identity = ["dataset", "house", "channel", "on_start", "on_end"]
    dup = eligible.duplicated(identity)
    new.loc[eligible.index[dup], "reason"] = "duplicate_source"
    new.to_csv(out / "candidates.csv", index=False)
    combined = pd.concat([old, new[new.reason == "eligible"]], ignore_index=True)
    assert not combined.event_id.duplicated().any() and not combined.duplicated(identity).any()
    combined.to_csv(out / "expanded.csv", index=False)
    counts = new.groupby(["dataset","house","appliance","reason"]).size().unstack(fill_value=0)
    counts["detected"] = counts.sum(axis=1)
    counts.to_csv(out / "counts.csv")
    print(counts.to_string())
    print("Original, expanded, hash matches:", len(old), len(combined), len(collisions))
    print(combined.groupby(["dataset", "appliance"]).size())
    (out / "manifest.json").write_text(json.dumps(dict(training_sha256=digest,
        selection_sha256=sha(metadata), original_manifest_sha256=training.reference_manifest_hash(
            training.REFERENCE_ROOT), training_rows=len(data), excluded=sorted(excluded),
        intervals="unix seconds, exclusive end", historic_observation_flags="not exported"), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data_path, args.out)
