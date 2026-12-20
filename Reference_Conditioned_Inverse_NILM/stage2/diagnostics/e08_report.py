"""Compare E08-A and E08-B from the same directly supervised checkpoint, validation only."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from e07_gate import (MARTNILMAdapter, PredictionBundle, _configure_cuda, apply_power_postprocess_pair,
                      apply_state_calibration, diagnostics, evaluate_bundle, load_yaml, predict,
                      resolve_power_postprocess, save_paper_metrics_figure, waveform)
from e11_report import paired_days
from evaluation.event_diagnostics import _runs, _delta_snr_db


def match_events(true, pred):
    """Maximise total overlap within one sequence. Leave non-overlapping events unmatched."""
    if not true or not pred:
        return {}
    a, b = np.array(true).T
    c, d = np.array(pred).T
    intersection = np.maximum(0, np.minimum(b[:, None], d)-np.maximum(a[:, None], c)+1)
    iou = intersection / ((b-a+1)[:, None]+(d-c+1)-intersection)
    left, right = linear_sum_assignment(-iou)
    return {i: (j, iou[i, j]) for i, j in zip(left, right) if iou[i, j] > 0}


def event_rows(label, sub, rows):
    """Mark partial and missing events separately. CSV endpoints are inclusive."""
    segments = sub.segment_ids
    for i, app in enumerate(sub.appliances):
        valid = (rows.aggregate_observed.eq(1) & rows[app+"_observed"].eq(1)).to_numpy()
        for seg in np.unique(segments):
            pos = np.flatnonzero(segments == seg)
            idx = rows.index.to_numpy()[pos]
            mains = rows["aggregate"].to_numpy()[pos]
            target = sub.y_true_watts[pos, i]
            true = _runs(sub.y_true_on[pos, i], segments[pos])
            pred = _runs(sub.y_pred_on[pos, i], segments[pos])
            matches = match_events(true, pred)
            used = {j for j, _ in matches.values()}
            for k, (a, b) in enumerate(true):
                j, overlap = matches.get(k, (None, 0.))
                full = a > 0 and b+1 < len(pos) and valid[pos[a-1:b+2]].all()
                yield dict(method=label, appliance=app, segment=seg, start=idx[a], end=idx[b],
                           complete_observed=full, samples=b-a+1, iou=overlap,
                           predicted_start=idx[pred[j][0]] if j is not None else None,
                           predicted_end=idx[pred[j][1]] if j is not None else None,
                           snr_db=_delta_snr_db(mains, target, a, b, segments[pos]),
                           interruptions=int(np.sum(np.diff(sub.y_pred_on[pos[a:b+1], i].astype(int)) < 0)))
            for j, (c, d) in enumerate(pred):
                if j not in used:
                    yield dict(method=label, appliance=app, segment=seg,
                               predicted_start=idx[c], predicted_end=idx[d])


def scenarios(label, sub, rows, post):
    true, power = apply_power_postprocess_pair(sub.y_true_watts, sub.y_pred_watts, post)
    agg = rows["aggregate"].to_numpy()
    all_valid = rows[[a+"_observed" for a in sub.appliances]].eq(1).all(axis=1).to_numpy()
    for i, app in enumerate(sub.appliances):
        valid = (rows.aggregate_observed.eq(1) & rows[app+"_observed"].eq(1)).to_numpy()
        on = sub.y_true_on[:, i].astype(bool)
        detected = sub.y_pred_on[:, i].astype(bool)
        masks = {"all": valid, "TP": valid & on & detected, "FP": valid & ~on & detected,
                 "FN": valid & on & ~detected, "TN": valid & ~on & ~detected}
        for key, values in [("other", agg-true[:, i]), ("residual", agg-true.sum(1))]:
            for k, low in enumerate([0, 100, 200, 400, 800]):
                band = np.digitize(values, [100, 200, 400, 800]) == k
                masks[f"{key}_bin{low}"] = valid & band & (all_valid if key == "residual" else True)
        count = np.minimum(2, sub.y_true_on.sum(1)-on)
        for k in range(3):
            masks[f"concurrent_{k}"] = valid & all_valid & (count == k)
        for name, keep in masks.items():
            tp = keep & on & detected
            err = abs(true[:, i]-power[:, i])
            yield dict(method=label, appliance=app, group=name, n=keep.sum(), on=(keep & on).sum(),
                       missed=(keep & on & ~detected).sum(), detected_true=tp.sum(),
                       mae=err[keep].mean() if keep.any() else np.nan,
                       mean_pred=power[keep, i].mean() if keep.any() else np.nan,
                       leakage_wh=power[keep & ~on, i].sum()*8/3600)


def run(run_dir, base, data, out, windows):
    out.mkdir(parents=True, exist_ok=False)
    cfg = load_yaml(run_dir / "config_merged.yaml")
    assert cfg["model"]["architecture"]["gate_mode"] == "none"
    adapter = MARTNILMAdapter(cfg, data_root=str(data.resolve()))
    if windows is None:
        # Read the unscaled head via E07's hook and compute a soft diagnostic in one pass.
        _configure_cuda(cfg["model"]["training"])
        cfg["model"]["architecture"]["gate_mode"] = "soft"
        predict(adapter, run_dir / "best.pt", out)
        windows = out / "windows.npz"
    loader = adapter._data_loader()
    cal = load_yaml(run_dir / "state_calibration.json")
    saved = PredictionBundle.load(run_dir / "validation_predictions.npz")
    baseline = PredictionBundle.load(base / "validation_predictions.npz")
    # Fixed-window replay. Never infer missing raw watts by dividing by the state score.
    w = np.load(windows)
    z, times = loader.reconstruct_timeline_from_windows("validation", w["raw_z"])
    soft_z, _ = loader.reconstruct_timeline_from_windows("validation", w["soft_z"])
    q, _ = loader.reconstruct_timeline_from_windows("validation", w["score"].astype(np.float64))
    np.testing.assert_array_equal(times, saved.csv_timesteps)
    np.testing.assert_array_equal(apply_state_calibration(saved, cal).y_pred_on, saved.y_pred_on)
    raw = replace(saved, y_pred_watts=loader.denorm_to_watts(z), y_pred_state_prob=q)
    soft = replace(raw, y_pred_watts=loader.denorm_to_watts(soft_z))
    hard = apply_state_calibration(raw, cal)
    for attr in ["csv_timesteps", "segment_ids", "y_true_watts", "y_true_on", "appliances"]:
        np.testing.assert_array_equal(getattr(hard, attr), getattr(baseline, attr))
    ref_norm = load_yaml(base / "config_merged.yaml")["experiment"]["normalization"]
    norm = cfg["experiment"]["normalization"]
    # The two exports have different float64 rounding. Verify equality at loader precision.
    for key in ["mean", "std"]:
        assert np.float32(ref_norm["aggregate"][key]) == np.float32(norm["aggregate"][key])
        for app in hard.appliances:
            assert np.float32(ref_norm["appliances"][app][key]) == np.float32(norm["appliances"][app][key])
    post = resolve_power_postprocess(cfg["experiment"], hard.appliances, cfg["model"])
    models = {"MART-NILM": baseline, "E08-A saved": saved,
              "E08-A": hard, "E08-B": replace(raw, y_pred_on=hard.y_pred_on),
              "soft": replace(soft, y_pred_on=hard.y_pred_on), "double": apply_state_calibration(soft, cal),
              "fixed 0.5": apply_state_calibration(raw, {"thresholds": dict.fromkeys(raw.appliances, .5)})}
    models["E08-B"].save(out / "ungated.npz")
    csv = data / cfg["experiment"]["csv"]["validation_file"]
    frame = pd.read_csv(csv)
    rows = frame.iloc[hard.csv_timesteps]
    assert not rows.duplicated(["dataset", "house", "sequence_id", "unix_time"]).any()
    # The standard loader floors predictions at 0 W during denormalization.
    # Recover signed watts separately, before either clipping or hard masking.
    signed = z * loader.norm.target_std + loader.norm.target_mean
    np.testing.assert_allclose(np.maximum(signed, 0), raw.y_pred_watts)
    np.savez_compressed(out / "signed.npz", watts=signed, times=times)
    houses = rows.dataset.astype(str) + "_" + rows.house.astype(str)
    groups = {"mixed": np.ones(len(rows), dtype=bool)}
    groups.update({h: (houses == h).to_numpy() for h in sorted(houses.unique(), reverse=True)})
    metrics, diag, context, events, effects = [], [], [], [], []
    for house, select in groups.items():
        part = rows[select]
        fields = ("y_true_watts", "y_true_on", "y_pred_watts", "y_pred_on",
                  "y_pred_state_prob", "csv_timesteps", "segment_ids")
        powers = {}
        for name, bundle in models.items():
            sub = replace(bundle, **{k: getattr(bundle, k)[select] for k in fields})
            table = evaluate_bundle(sub, power_postprocess=post, state_label_source="csv",
                                    sample_seconds=8, event_tolerance_seconds=16)
            metrics.append(table.assign(house=house, method=name))
            for r in diagnostics(sub, part, post, name):
                app = r["appliance"]
                keep = part.aggregate_observed.eq(1) & part[app+"_observed"].eq(1)
                if r["group"] != "all":
                    keep &= part["aggregate"].ge(500) == (r["group"] == "high")
                if name in ("E08-A", "E08-B") and keep.any():
                    values = signed[select, sub.appliances.index(app)]
                    r["raw_negative_fraction"] = (values[keep.to_numpy()] < 0).mean()
                diag.append(dict(house=house, **r))
            truth, powers[name] = apply_power_postprocess_pair(sub.y_true_watts, sub.y_pred_watts, post)
            if house == "mixed":
                continue
            if name in ("MART-NILM", "E08-A", "E08-B"):
                context.extend(dict(house=house, **r) for r in scenarios(name, sub, part, post))
                delta = abs(truth-powers[name])-abs(truth-powers["MART-NILM"])
                lo, hi = paired_days(part.unix_time.to_numpy()//86400, delta)
                effects.append(dict(house=house, method=name, delta=delta.mean(), low=lo, high=hi))
            if name in ("MART-NILM", "E08-A"):
                events.extend(dict(house=house, **r) for r in event_rows(name, sub, part))
            if name == "E08-B":
                folder = out / house
                folder.mkdir()
                waveform(part, sub, powers, cal, folder)
    scores = pd.concat(metrics, ignore_index=True)
    scores.to_csv(out / "metrics.csv", index=False)
    for file, records in [("diagnostics", diag), ("scenarios", context), ("events", events), ("paired", effects)]:
        pd.DataFrame(records).to_csv(out / (file+".csv"), index=False)
    paper = [(name, *[scores[(scores.house == h) & (scores.method == name)] for h in list(groups)[1:]])
             for name in ["MART-NILM", "E08-A saved", "E08-A", "E08-B"]]
    save_paper_metrics_figure(paper, out / "validation.png")
    files = [p / f for p in (base, run_dir) for f in ("best.pt", "config_merged.yaml",
              "validation_predictions.npz", "state_calibration.json")]
    manifest = dict(epoch=load_yaml(run_dir/"training_time.json")["best_epoch"],
                    rows=len(frame), covered=len(rows), calibration=cal,
                    mask_changes=int((hard.y_pred_on != saved.y_pred_on).sum()),
                    replay_diff_w=float(np.abs(hard.y_pred_watts-saved.y_pred_watts).mean()),
                    sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files+[csv,windows]})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(scores.query("appliance == 'overall'")[["house","method","mae","on_mae","off_mae",
                                                "average_precision","f1"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, help="Reuse E07-format outputs of this E08 checkpoint.")
    for arg in ["run", "baseline", "data-path", "out"]:
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    run(args.run, args.baseline, args.data_path, args.out, args.windows)
